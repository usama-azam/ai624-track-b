/*
 * AI624 B2 — adaptive-bitrate learned compression over a bandwidth-constrained link.
 *   OV7675 camera (QCIF RGB565) -> int8 encoder (row-streamed) -> N ordered latent
 *   channels, b bits each -> first k channels -> BLE notify (or USB serial) -> host decoder.
 * Sending fewer channels lowers the bitrate WITHOUT re-encoding.
 *
 * Commands (ASCII line over USB serial, or a write to the BLE control characteristic):
 *   INFO | MEM | PROFILE
 *   STREAM 0|1            continuous capture -> encode -> send
 *   SNAP                  one frame, all N channels (progressive-channel demo)
 *   RAW                   one raw RGB565 camera frame (host-side decoder-capacity demo)
 *   BOTH                  one capture sent raw AND encoded (bit-exact host/device agreement check)
 *   K <k>                 fixed prefix length
 *   BUDGET <bytes>        per-frame payload budget -> largest prefix that fits
 *   BW <bytes_per_s>      emulated link budget (0 = off): frames are paced to BW, prefix = BW/FPS
 *   FPS <f>               target frame rate used with BW
 *   LINK ble|serial       transport for frames (default: BLE if a central is connected)
 *   MTU <n>               negotiated ATT MTU reported by the host
 *   TPUT <ms>             throughput test: dummy payload as fast as possible for <ms>
 *   DISC                  drop the BLE link (clears a central that went away without disconnecting)
 *   GAP <us>              BLE pacing: minimum time between notifications (ArduinoBLE silently drops
 *                         notifications written faster than the connection events can carry them)
 *   ICACHE 0|1            nRF52840 flash cache off/on (lineage measurement)
 *   KERNEL ref|fast       reference conv kernel vs im2col+SMLAD kernel (lineage measurement)
 * Device text output lines start with '#'. Serial frames: A5 5A len(u32) payload sum8.
 */
#include <Arduino.h>
#include <Arduino_OV767X_TinyMLx.h>
#include "config.h"
#include "mem_stats.h"
#include "src/b2/b2_enc.h"
#include "src/b2/encoder_model.h"
#if B2_USE_BLE
#include <ArduinoBLE.h>
#endif

#define CAM_W 176
#define CAM_H 144
#define HW (B2_LAT_H * B2_LAT_W)
#define CHAN_BYTES ((HW * B2_BITS + 7) / 8)

static uint8_t g_frame[CAM_W * CAM_H * 2];                 // camera RGB565
static int8_t g_latent[HW * B2_N_CH];
static uint8_t g_codes[HW * B2_N_CH];
static uint8_t g_packet[20 + CHAN_BYTES * B2_N_CH];
#if B2_STREAMING
__attribute__((aligned(4))) static uint8_t g_work[B2_RING_BYTES];
#else
// naive: full RGB888 input + every intermediate feature map
static int8_t g_naive_in[CAM_W * CAM_H * 3];
__attribute__((aligned(4))) static int8_t g_naive_maps[B2_NAIVE_MAP_BYTES];
#endif
static b2_net_t g_net;

static int g_k = B2_N_CH;
static uint32_t g_budget = 0, g_bw = 0;
static float g_fps_target = 2.0f;
static bool g_stream = false;
static int g_link = 0;          // 0 auto, 1 ble, 2 serial
static int g_mtu = B2_DEFAULT_MTU;
static uint16_t g_frame_id = 0;
static uint32_t g_cap_us = 0, g_enc_us = 0, g_pack_us = 0, g_send_us = 0;
static char g_line[96]; static int g_line_len = 0;
static bool g_icache = true;

#if B2_USE_BLE
BLEService g_svc(B2_SVC_UUID);
BLECharacteristic g_data(B2_DATA_UUID, BLENotify, B2_MAX_NOTIFY, false);
BLECharacteristic g_ctrl(B2_CTRL_UUID, BLEWrite | BLEWriteWithoutResponse, 64, false);
static bool g_ble_ok = false;
static uint32_t g_gap_us = B2_BLE_GAP_US;
static uint32_t g_notify_fail = 0;
// every control write is queued from the BLE event handler (polling written() once per loop lost commands
// that arrived during an encode or back-to-back)
static char g_cmdq[8][65]; static volatile uint8_t g_cmd_head = 0, g_cmd_tail = 0;
static void on_ctrl_written(BLEDevice, BLECharacteristic c) {
  const uint8_t nxt = (g_cmd_head + 1) & 7;
  if (nxt == g_cmd_tail) return;                       // queue full: drop
  int n = c.valueLength(); if (n > 64) n = 64;
  char* q = g_cmdq[g_cmd_head];
  memcpy(q, c.value(), n); q[n] = 0;
  for (int i = 0; i < n; i++) if (q[i] == '\n' || q[i] == '\r') q[i] = 0;
  g_cmd_head = nxt;
}
extern "C" int ble_fix_pending(void);   // ble_fix.cpp: ArduinoBLE controller-buffer bookkeeping
extern "C" int ble_fix_max(void);
extern "C" void ble_fix_reset(void);
extern "C" void ble_fix_drop_all(void);
static uint32_t g_ble_disconnects = 0, g_ble_buf_timeouts = 0;
static volatile bool g_readvertise = false;   // set on disconnect, handled in loop() (not inside poll)
static void on_ble_connect(BLEDevice) { Serial.print("#BLE connected t_ms="); Serial.println(millis()); }
static void on_ble_disconnect(BLEDevice) {
  ble_fix_reset(); g_ble_disconnects++; g_readvertise = true;
  Serial.print("#BLE disconnected t_ms="); Serial.println(millis());
}
// wait (polling) until the controller has a free ACL buffer; false on disconnect or timeout.
// Never lets ArduinoBLE's own unbounded wait in sendAclPkt() run.
static bool ble_wait_buffer(uint32_t timeout_ms, bool drain) {
  const uint32_t t0 = millis();
  while (drain ? ble_fix_pending() > 0 : ble_fix_pending() >= ble_fix_max()) {
    BLE.poll();
    if (!BLE.connected()) return false;
    if (millis() - t0 > timeout_ms) { g_ble_buf_timeouts++; return false; }
  }
  return true;
}
// paced, retried notification: returns false only if the central disconnected / stalled
static bool ble_notify(const uint8_t* pkt, int n) {
  static uint32_t last = 0;
  while ((uint32_t)(micros() - last) < g_gap_us) BLE.poll();
  if (!BLE.connected() || !ble_wait_buffer(1000, false)) return false;
  const uint32_t t0 = millis();
  while (!g_data.writeValue(pkt, n)) {
    g_notify_fail++;
    BLE.poll();
    if (!BLE.connected() || millis() - t0 > 2000) return false;
  }
  last = micros();
  BLE.poll();
  return true;
}
#endif

static uint32_t now_us_cb(void) { return micros(); }

// ------------------------------------------------------------ transport
static bool ble_active() {
#if B2_USE_BLE
  if (g_link == 2 || !g_ble_ok) return false;
  return BLE.connected();
#else
  return false;
#endif
}

static void send_bytes(uint8_t type, const uint8_t* a, uint32_t na, const uint8_t* b, uint32_t nb) {
  const uint32_t t0 = micros();
  if (ble_active()) {
#if B2_USE_BLE
    const int chunk = (g_mtu - 3 - 2) < 18 ? 18 : (g_mtu - 3 - 2 > B2_MAX_NOTIFY - 2 ? B2_MAX_NOTIFY - 2 : g_mtu - 3 - 2);
    uint8_t pkt[B2_MAX_NOTIFY];
    uint32_t total = na + nb, off = 0; uint8_t seq = 0;
    while (off < total && BLE.connected()) {
      const uint32_t n = total - off < (uint32_t)chunk ? total - off : (uint32_t)chunk;
      pkt[0] = seq++;
      pkt[1] = (off == 0 ? 1 : 0) | (off + n == total ? 2 : 0) | (type << 4);
      for (uint32_t i = 0; i < n; i++) { uint32_t j = off + i; pkt[2 + i] = j < na ? a[j] : b[j - na]; }
      if (!ble_notify(pkt, n + 2)) break;
      off += n;
    }
#endif
  } else {
    uint8_t hdr[7] = { 0xA5, 0x5A, 0, 0, 0, 0, type };
    const uint32_t len = na + nb + 1;  // + type byte
    hdr[2] = len & 0xFF; hdr[3] = (len >> 8) & 0xFF; hdr[4] = (len >> 16) & 0xFF; hdr[5] = (len >> 24) & 0xFF;
    uint8_t sum = type;
    for (uint32_t i = 0; i < na; i++) sum += a[i];
    for (uint32_t i = 0; i < nb; i++) sum += b[i];
    Serial.write(hdr, 7);
    if (na) Serial.write(a, na);
    if (nb) Serial.write(b, nb);
    Serial.write(&sum, 1);
  }
  g_send_us = micros() - t0;
}

// ------------------------------------------------------------ pipeline
static void capture() {
#if B2_USE_BLE
  // OV767X_TinyMLx::readFrame() runs with interrupts OFF for the whole frame (~250 ms), which starves the
  // BLE controller; make sure no notification is still in flight before that happens.
  if (ble_active()) { ble_wait_buffer(500, true); BLE.poll(); }
#endif
  const uint32_t t0 = micros();
  Camera.readFrame(g_frame);
  g_cap_us = micros() - t0;
}

#if !B2_STREAMING
static const int8_t* naive_get_row(void* ctx, int iy) {
  const int l = (int)(intptr_t)ctx;
  int8_t* base = l == 0 ? g_naive_in : g_naive_maps + B2_NAIVE_OFFSETS[l - 1];
  return base + (size_t)iy * g_net.W[l] * B2_LAYERS[l].cin;
}
#endif

static void encode() {
  const uint32_t t0 = micros();
#if B2_STREAMING
  b2_rgb565_src_t src = { g_frame, CAM_W };
  b2_encode(&g_net, b2_src_rgb565, &src, g_latent);
#else
  b2_rgb565_src_t src = { g_frame, CAM_W };
  for (int y = 0; y < CAM_H; y++) b2_src_rgb565(&src, y, g_naive_in + (size_t)y * CAM_W * 3);
  for (int l = 0; l < B2_N_LAYERS; l++) {
    const uint32_t tl = micros();
    int8_t* dst = l == B2_N_LAYERS - 1 ? g_latent : g_naive_maps + B2_NAIVE_OFFSETS[l];
    nm_qconv2d_rows(&B2_LAYERS[l], naive_get_row, (void*)(intptr_t)l, g_net.H[l], g_net.W[l], 0, g_net.H[l + 1], g_net.W[l + 1], dst);
    g_net.layer_us[l] = micros() - tl;
  }
#endif
  const uint32_t t1 = micros();
  b2_latent_codes(g_latent, HW, B2_N_CH, B2_CODE_LUT, g_codes);
  g_enc_us = t1 - t0;
  g_pack_us = micros() - t1;
}

static int choose_k() {
  uint32_t budget = g_budget;
  if (g_bw) budget = (uint32_t)(g_bw / g_fps_target);
  if (!budget) return g_k;
  int k = (int)(budget / CHAN_BYTES);
  if (k < 1) k = 1;
  if (k > B2_N_CH) k = B2_N_CH;
  return k;
}

static void send_latent(int k) {
  const uint32_t t0 = micros();
  uint8_t* h = g_packet;
  h[0] = 'B'; h[1] = '2'; h[2] = g_frame_id & 0xFF; h[3] = g_frame_id >> 8;
  h[4] = B2_N_CH; h[5] = B2_BITS; h[6] = (uint8_t)k; h[7] = 1;
  h[8] = B2_LAT_H & 0xFF; h[9] = B2_LAT_H >> 8; h[10] = B2_LAT_W & 0xFF; h[11] = B2_LAT_W >> 8;
  memcpy(h + 12, &g_cap_us, 4); memcpy(h + 16, &g_enc_us, 4);
  const int n = b2_pack(g_codes, HW, k, B2_BITS, g_packet + 20);
  g_pack_us += micros() - t0;
  send_bytes(1, g_packet, 20 + n, 0, 0);
  g_frame_id++;
}

static void send_raw() {
  uint8_t h[20] = { 'B', '2', (uint8_t)(g_frame_id & 0xFF), (uint8_t)(g_frame_id >> 8), 0, 0, 0, 2,
                    CAM_H & 0xFF, CAM_H >> 8, CAM_W & 0xFF, CAM_W >> 8 };
  memcpy(h + 12, &g_cap_us, 4);
  send_bytes(2, h, 20, g_frame, sizeof(g_frame));
}

// ------------------------------------------------------------ reporting
static void print_info() {
  Serial.print("#INFO {\"model\":\""); Serial.print(B2_ENC_TAG);
  Serial.print("\",\"streaming\":"); Serial.print(B2_STREAMING);
  Serial.print(",\"N\":"); Serial.print(B2_N_CH); Serial.print(",\"bits\":"); Serial.print(B2_BITS);
  Serial.print(",\"lat_h\":"); Serial.print(B2_LAT_H); Serial.print(",\"lat_w\":"); Serial.print(B2_LAT_W);
  Serial.print(",\"chan_bytes\":"); Serial.print(CHAN_BYTES);
  Serial.print(",\"layers\":"); Serial.print(B2_N_LAYERS);
  Serial.print(",\"enc_macs\":"); Serial.print((uint32_t)B2_ENC_MACS);
  Serial.print(",\"ring_bytes\":"); Serial.print((uint32_t)B2_RING_BYTES);
  Serial.print(",\"k\":"); Serial.print(g_k); Serial.print(",\"budget\":"); Serial.print(g_budget);
  Serial.print(",\"bw\":"); Serial.print(g_bw); Serial.print(",\"mtu\":"); Serial.print(g_mtu);
#if B2_USE_BLE
  Serial.print(",\"ble\":"); Serial.print(g_ble_ok); Serial.print(",\"ble_connected\":"); Serial.print(BLE.connected());
#endif
  Serial.println("}");
}

static void profile() {
  capture();
  encode();
  const uint32_t t0 = micros();
  int n = b2_pack(g_codes, HW, B2_N_CH, B2_BITS, g_packet + 20);
  const uint32_t tp = micros() - t0;
  Serial.print("#PROFILE {\"kernel\":\""); Serial.print(g_net.fast ? "fast" : "ref");
  Serial.print("\",\"icache\":"); Serial.print((NRF_NVMC->ICACHECNF & 1) ? 1 : 0);
  Serial.print(",\"cpu_hz\":"); Serial.print(SystemCoreClock);
  Serial.print(",\"capture_us\":"); Serial.print(g_cap_us);
  Serial.print(",\"encode_us\":"); Serial.print(g_enc_us);
  for (int l = 0; l < B2_N_LAYERS; l++) { Serial.print(",\"layer"); Serial.print(l); Serial.print("_us\":"); Serial.print(g_net.layer_us[l]); }
  Serial.print(",\"codes_us\":"); Serial.print(g_pack_us);
  Serial.print(",\"pack_all_us\":"); Serial.print(tp);
  Serial.print(",\"payload_all\":"); Serial.print(n);
  Serial.print(",\"macs\":"); Serial.print((uint32_t)B2_ENC_MACS);
  Serial.print(",\"cycles_per_mac\":"); Serial.print((float)g_enc_us * (SystemCoreClock / 1e6f) / (float)B2_ENC_MACS, 3);
  Serial.println("}");
}

static void throughput(uint32_t ms) {
  static uint8_t dummy[B2_MAX_NOTIFY];
  for (int i = 0; i < B2_MAX_NOTIFY; i++) dummy[i] = (uint8_t)i;
  uint32_t sent = 0; const uint32_t t0 = millis();
  const bool ble = ble_active();
  while (millis() - t0 < ms) {
#if B2_USE_BLE
    if (ble) {
      const int n = (g_mtu - 3 > B2_MAX_NOTIFY ? B2_MAX_NOTIFY : g_mtu - 3);
      if (!BLE.connected()) break;
      dummy[0] = (uint8_t)(sent / n); dummy[1] = 0x30;   // seq, type 3 = throughput filler
      if (ble_notify(dummy, n)) sent += n;
      continue;
    }
#endif
    send_bytes(3, dummy, 200, 0, 0); sent += 200;
  }
  const uint32_t dt = millis() - t0;
  Serial.print("#TPUT {\"link\":\""); Serial.print(ble ? "ble" : "serial");
  Serial.print("\",\"bytes\":"); Serial.print(sent); Serial.print(",\"ms\":"); Serial.print(dt);
  Serial.print(",\"Bps\":"); Serial.print(1000.0f * sent / (dt ? dt : 1), 1);
#if B2_USE_BLE
  Serial.print(",\"gap_us\":"); Serial.print(g_gap_us); Serial.print(",\"notify_retries\":"); Serial.print(g_notify_fail);
  Serial.print(",\"buf_timeouts\":"); Serial.print(g_ble_buf_timeouts); Serial.print(",\"disconnects\":"); Serial.print(g_ble_disconnects);
#endif
  Serial.println("}");
}

// ------------------------------------------------------------ commands
static void handle(char* line) {
  char* sp = strchr(line, ' ');
  const char* arg = sp ? sp + 1 : "";
  if (sp) *sp = 0;
  if (!strcmp(line, "INFO")) print_info();
  else if (!strcmp(line, "MEM")) { MemReport r = mem_report(); (void)r; Serial.print("#"); mem_print_json(Serial, "now"); }
  else if (!strcmp(line, "PROFILE")) profile();
  else if (!strcmp(line, "STREAM")) { g_stream = atoi(arg) != 0; Serial.println("#OK"); }
  else if (!strcmp(line, "SNAP")) { capture(); encode(); send_latent(B2_N_CH); }
  else if (!strcmp(line, "RAW")) { capture(); send_raw(); }
  else if (!strcmp(line, "BOTH")) { capture(); send_raw(); encode(); send_latent(B2_N_CH); }
  else if (!strcmp(line, "K")) { g_k = constrain(atoi(arg), 1, B2_N_CH); g_budget = 0; g_bw = 0; Serial.println("#OK"); }
  else if (!strcmp(line, "BUDGET")) { g_budget = (uint32_t)atol(arg); g_bw = 0; Serial.print("#OK k="); Serial.println(choose_k()); }
  else if (!strcmp(line, "BW")) { g_bw = (uint32_t)atol(arg); Serial.print("#OK k="); Serial.println(choose_k()); }
  else if (!strcmp(line, "FPS")) { g_fps_target = atof(arg); if (g_fps_target <= 0) g_fps_target = 1; Serial.println("#OK"); }
  else if (!strcmp(line, "LINK")) { g_link = !strcmp(arg, "ble") ? 1 : (!strcmp(arg, "serial") ? 2 : 0); Serial.println("#OK"); }
  else if (!strcmp(line, "MTU")) { g_mtu = constrain(atoi(arg), 23, B2_MAX_NOTIFY + 3); Serial.println("#OK"); }
  else if (!strcmp(line, "TPUT")) throughput((uint32_t)atol(arg));
#if B2_USE_BLE
  else if (!strcmp(line, "DISC")) { if (BLE.connected()) BLE.disconnect(); g_readvertise = true; Serial.println("#OK disc"); }
  else if (!strcmp(line, "GAP")) { g_gap_us = (uint32_t)atol(arg); Serial.print("#OK gap_us="); Serial.println(g_gap_us); }
#endif
  else if (!strcmp(line, "ICACHE")) { g_icache = atoi(arg) != 0; NRF_NVMC->ICACHECNF = g_icache ? NVMC_ICACHECNF_CACHEEN_Msk : 0; Serial.println("#OK"); }
  else if (!strcmp(line, "KERNEL")) { g_net.fast = strcmp(arg, "ref") != 0; Serial.print("#OK kernel="); Serial.println(g_net.fast ? "fast" : "ref"); }
  else if (line[0]) { Serial.print("#ERR unknown "); Serial.println(line); }
}

static void serial_tick() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') { g_line[g_line_len] = 0; handle(g_line); g_line_len = 0; }
    else if (g_line_len < (int)sizeof(g_line) - 1) g_line[g_line_len++] = c;
  }
}

void setup() {
  mem_paint_stack();
  NRF_NVMC->ICACHECNF = NVMC_ICACHECNF_CACHEEN_Msk;   // nRF52840 flash instruction/data cache (off at reset)
  Serial.begin(B2_SERIAL_BAUD);
  const uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) {}
  b2_geometry(&g_net, B2_LAYERS, B2_N_LAYERS, CAM_H, CAM_W);
  g_net.now_us = now_us_cb;
#if B2_STREAMING
  if (b2_bind(&g_net, g_work, sizeof(g_work)) != 0) Serial.println("#ERR ring memory");
#endif
  if (!Camera.begin(QCIF, RGB565, B2_CAM_FPS, OV7675)) Serial.println("#ERR camera init failed");
#if B2_USE_BLE
  g_ble_ok = BLE.begin();
  if (g_ble_ok) {
    BLE.setLocalName(B2_BLE_NAME); BLE.setDeviceName(B2_BLE_NAME);
    BLE.setAdvertisedService(g_svc);
    g_svc.addCharacteristic(g_data); g_svc.addCharacteristic(g_ctrl);
    g_ctrl.setEventHandler(BLEWritten, on_ctrl_written);
    BLE.setEventHandler(BLEConnected, on_ble_connect);
    BLE.setEventHandler(BLEDisconnected, on_ble_disconnect);
    BLE.addService(g_svc);
    BLE.setConnectionInterval(6, 12);   // 7.5-15 ms requested; the central decides
    BLE.advertise();
  } else Serial.println("#ERR BLE init failed");
#endif
  Serial.println("#B2 encoder ready");
  print_info();
  Serial.print("#"); mem_print_json(Serial, "boot");
}

void loop() {
  serial_tick();
#if B2_USE_BLE
  if (g_ble_ok) {
    BLE.poll();
    if (g_readvertise && !BLE.connected()) {   // ArduinoBLE does not always resume advertising after a drop
      g_readvertise = false; g_stream = false;  // stop streaming until a host reconnects and asks again
      int rc = BLE.advertise();
      if (!rc) {                                // controller refused: it still has a stale connection
        ble_fix_drop_all();
        const uint32_t t0 = millis(); while (millis() - t0 < 300) BLE.poll();
        ble_fix_reset();
        rc = BLE.advertise();
      }
      Serial.print("#BLE advertising again rc="); Serial.println(rc);
    }
    while (g_cmd_tail != g_cmd_head) {   // commands queued by on_ctrl_written
      char buf[65]; memcpy(buf, g_cmdq[g_cmd_tail], sizeof(buf)); g_cmd_tail = (g_cmd_tail + 1) & 7;
      handle(buf);
    }
  }
#endif
  if (g_stream) {
    const uint32_t t0 = millis();
    capture();
    encode();
    const int k = choose_k();
    send_latent(k);
    if (g_bw) {   // emulate a link of g_bw bytes/s: hold the next frame until this one "arrived"
      const uint32_t need_ms = (uint32_t)(1000.0f * (20 + k * CHAN_BYTES) / g_bw);
      while (millis() - t0 < need_ms) {
#if B2_USE_BLE
        if (g_ble_ok) BLE.poll();
#endif
        serial_tick();
      }
    }
  }
}
