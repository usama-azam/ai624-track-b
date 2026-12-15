/*
 * AI624 B2 — adaptive-bitrate learned compression over a bandwidth-constrained link.
 *   OV7675 camera (QCIF RGB565) -> int8 encoder (row-streamed) -> N ordered latent
 *   channels, b bits each -> first k channels -> BLE notify (or USB serial) -> host decoder.
 * Sending fewer channels lowers the bitrate WITHOUT re-encoding.
 *
 * Commands (ASCII line over USB serial, or a write to the BLE control characteristic):
 *   INFO | MEM | PROFILE [IRQOFF|NOADV|SAME]   (diagnostic: interrupts masked / advertising stopped / re-encode last frame)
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
 *   DISC                  force-drop every BLE link, forget the peers, advertise again (clears a central that went
 *                         away without disconnecting, even when the controller already lost the link)
 *   HB                    (BLE only) host heartbeat, not queued; only resets the host-silence watchdog
 *   GUARD <ms>            keep polling BLE this long after the last notification before a capture
 *   HBTIMEOUT <ms>        host-silence watchdog base: drop a connected host silent longer than <ms> + the longest
 *                         stretch the board did not poll BLE since the host's last write (0 = off, default 8000)
 *   GAP <us>              BLE pacing: minimum time between notifications (ArduinoBLE silently drops
 *                         notifications written faster than the connection events can carry them)
 *   ICACHE 0|1            nRF52840 flash cache off/on (lineage measurement)
 *   KERNEL ref|fast       reference conv kernel vs im2col+SMLAD kernel (lineage measurement)
 *   WEXP 0|1              expanded-weight kernel (RAM weights, 4 channels per pass) on/off (default on)
 *   KMAX <k>              largest prefix while streaming (default B2_K_MAX = 12)
 *   OVERLAP 0|1           BLE: send frame i during the encode of frame i+1 (default on)
 *   ENC 0|1               encoder: 0 = main codec (s222), 1 = fast encoder (p8); same latent; frame header
 *                         byte 7 = type | encoder id << 4
 * Device text output lines start with '#'. Serial frames: A5 5A len(u32) payload sum8.
 */
#include <Arduino.h>
#include <Arduino_OV767X_TinyMLx.h>
#include "config.h"
#include "mem_stats.h"
#include "src/b2/b2_enc.h"
#include "src/b2/encoder_model.h"
// Two encoders in one firmware (2026-12-14): the main codec (encoder_model.h, B2_ prefix: s222) and the fast one
// (encoder_model_fast.h, B2F_ prefix: p8, from export_b2.py --prefix B2F_). Same latent, so payload, protocol and
// host side are shared; ENC 0|1 switches at run time and every frame header says which encoder made it.
#include "src/b2/encoder_model_fast.h"
#if B2F_N_CH != B2_N_CH || B2F_BITS != B2_BITS || B2F_LAT_H != B2_LAT_H || B2F_LAT_W != B2_LAT_W
#error "both encoders must have the same latent (N, bits, H, W)"
#endif
#if B2_USE_BLE
#include <ArduinoBLE.h>
#endif
static inline void wdt_kick() {
#if B2_HW_WATCHDOG_MS
  NRF_WDT->RR[0] = 0x6E524635UL;
#endif
}

#define CAM_W 176
#define CAM_H 144
#define HW (B2_LAT_H * B2_LAT_W)
#define CHAN_BYTES ((HW * B2_BITS + 7) / 8)

static uint8_t g_frame[CAM_W * CAM_H * 2];                 // camera RGB565
static int8_t g_latent[HW * B2_N_CH];
static uint8_t g_codes[HW * B2_N_CH];
static uint8_t g_packet[20 + CHAN_BYTES * B2_N_CH];
#if B2_STREAMING
#define RING_MAX (B2_RING_BYTES > B2F_RING_BYTES ? B2_RING_BYTES : B2F_RING_BYTES)
__attribute__((aligned(4))) static uint8_t g_work[RING_MAX];
#else
// naive: full RGB888 input + every intermediate feature map
static int8_t g_naive_in[CAM_W * CAM_H * 3];
__attribute__((aligned(4))) static int8_t g_naive_maps[B2_NAIVE_MAP_BYTES];
#endif
static b2_net_t g_net;
struct B2Model { const char* tag; const nm_qconv2d_t* L; int n; uint32_t macs; const uint8_t* lut; };
static const B2Model g_models[2] = {
  { B2_ENC_TAG, B2_LAYERS, B2_N_LAYERS, B2_ENC_MACS, B2_CODE_LUT },
  { B2F_ENC_TAG, B2F_LAYERS, B2F_N_LAYERS, B2F_ENC_MACS, B2F_CODE_LUT } };
static int g_model = 0;                                            // ENC 0|1
static bool g_wexp_on = true;
static uint32_t g_reset_reason = 0;   // nRF POWER->RESETREAS at boot: 1 pin, 2 watchdog, 4 soft reset, 8 lockup

static int g_kmax = B2_K_MAX < B2_N_CH ? B2_K_MAX : B2_N_CH;   // streaming cap (KMAX)
static int g_k = B2_K_MAX < B2_N_CH ? B2_K_MAX : B2_N_CH;
static bool g_overlap = B2_TX_OVERLAP;                             // OVERLAP 0|1
static uint32_t* g_wexp_buf = 0; static uint32_t g_wexp_bytes = 0;
static uint32_t* g_wexp_saved[B2_MAX_LAYERS];                      // for WEXP 0|1 (before/after measurement)
static uint32_t g_tx_us = 0;                                       // time spent sending inside the encoder hook
static uint32_t g_budget = 0, g_bw = 0;
static float g_fps_target = 2.0f;
static bool g_stream = false;
static int g_link = 0;          // 0 auto, 1 ble, 2 serial
static int g_mtu = B2_DEFAULT_MTU;
static uint16_t g_frame_id = 0;
static uint32_t g_cap_us = 0, g_enc_us = 0, g_pack_us = 0, g_send_us = 0;
static uint32_t g_cap_irqoff_us = 0;                 // part of the capture with interrupts off (Camera.readFrame)
static uint32_t g_cap_guard_ms = B2_CAP_GUARD_MS;   // BLE-only idle time before each capture
#define B2_CAM_VSYNC_PIN 8             // OV7670_VSYNC in OV767X_TinyMLx.h (Tiny ML shield wiring)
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
// Host-silence watchdog. Writes are only received inside BLE.poll(), and the board does not poll while it captures
// and encodes (~4 s with the fast kernel, ~10 s with KERNEL ref), so a live host can look silent for one such
// stretch plus its heartbeat periods. The limit therefore adapts: base + the longest stretch without polling since
// the host's last write. Base = 2 heartbeat periods (one heartbeat may be lost) + 2 s margin = 8 s.
// Idle board: a dead host is dropped after ~8 s; streaming with the fast kernel ~12 s; KERNEL ref ~18 s.
static volatile uint32_t g_last_rx_ms = 0;              // last control write (command or heartbeat) from the host
static uint32_t g_host_timeout_ms = B2_BLE_HOST_TIMEOUT_MS;   // base silence allowed (0 = watchdog off)
static uint32_t g_last_poll_ms = 0;                      // previous ble_poll()
static volatile uint32_t g_busy_max_ms = 0;              // longest stretch without polling since the last write
// every BLE poll of this sketch goes through here, so the stretches without polling are measured, whatever caused them
static void ble_poll() {
  wdt_kick();
  const uint32_t now = millis();
  const uint32_t gap = now - g_last_poll_ms;
  if (gap > g_busy_max_ms) g_busy_max_ms = gap;
  g_last_poll_ms = now;
  BLE.poll();   // may run on_ctrl_written, which clears g_busy_max_ms: a write after the stretch proves the host alive
}
static void on_ctrl_written(BLEDevice, BLECharacteristic c) {
  g_last_rx_ms = millis(); g_busy_max_ms = 0;
  if (c.valueLength() == 2 && !memcmp(c.value(), "HB", 2)) return;   // heartbeat: only proves the host is alive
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
extern "C" int ble_fix_force_drop(void);
static uint32_t g_ble_disconnects = 0, g_ble_buf_timeouts = 0, g_ble_forced_drops = 0;
static volatile bool g_readvertise = false;   // set on disconnect, handled in loop() (not inside poll)
static void on_ble_connect(BLEDevice) {
  g_last_rx_ms = millis(); g_busy_max_ms = 0;
  Serial.print("#BLE connected t_ms="); Serial.println(millis());
}
static void on_ble_disconnect(BLEDevice) {
  ble_fix_reset(); g_ble_disconnects++; g_readvertise = true;
  Serial.print("#BLE disconnected t_ms="); Serial.println(millis());
}
// drop every link even if the controller already lost it, forget the peers, stop streaming, advertise again
static void ble_force_drop(const char* why) {
  const int n = ble_fix_force_drop();
  g_ble_forced_drops++; g_stream = false; g_readvertise = true;
  Serial.print("#BLE forced drop ("); Serial.print(why); Serial.print(") peers="); Serial.print(n);
  Serial.print(" t_ms="); Serial.println(millis());
}
// wait (polling) until the controller has a free ACL buffer; false on disconnect or timeout.
// Never lets ArduinoBLE's own unbounded wait in sendAclPkt() run.
static bool ble_wait_buffer(uint32_t timeout_ms, bool drain) {
  const uint32_t t0 = millis();
  while (drain ? ble_fix_pending() > 0 : ble_fix_pending() >= ble_fix_max()) {
    ble_poll();
    if (!BLE.connected()) return false;
    if (millis() - t0 > timeout_ms) { g_ble_buf_timeouts++; return false; }
  }
  return true;
}
static uint32_t g_notify_last_us = 0;   // time of the last notification (pacing, shared by both send paths)
// paced, retried notification: returns false only if the central disconnected / stalled
static bool ble_notify(const uint8_t* pkt, int n) {
  uint32_t& last = g_notify_last_us;
  while ((uint32_t)(micros() - last) < g_gap_us) ble_poll();
  if (!BLE.connected() || !ble_wait_buffer(1000, false)) return false;
  const uint32_t t0 = millis();
  while (!g_data.writeValue(pkt, n)) {
    g_notify_fail++;
    ble_poll();
    if (!BLE.connected() || millis() - t0 > 2000) return false;
  }
  last = micros();
  ble_poll();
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

#if B2_USE_BLE
// payload bytes per notification (2-byte seq/flags header in front)
static int ble_chunk() {
  return (g_mtu - 3 - 2) < 18 ? 18 : (g_mtu - 3 - 2 > B2_MAX_NOTIFY - 2 ? B2_MAX_NOTIFY - 2 : g_mtu - 3 - 2);
}
// ---- overlapped sender (2026-12-14): one latent frame in g_packet, sent a notification at a time from the
// encoder's row hook, so the link time hides behind the next frame's encode. Same packets as send_bytes().
static uint32_t g_tx_len = 0, g_tx_off = 0; static uint8_t g_tx_seq = 0;
static bool tx_pending() { return g_tx_off < g_tx_len; }
static void tx_start(uint32_t len) { g_tx_len = len; g_tx_off = 0; g_tx_seq = 0; }
// non-blocking: send at most one notification if pacing and the controller allow it
static void tx_pump() {
  if (!tx_pending()) return;
  if (!BLE.connected()) { g_tx_len = g_tx_off = 0; return; }
  const uint32_t t0 = micros();
  if ((uint32_t)(t0 - g_notify_last_us) < g_gap_us) return;
  ble_poll();
  if (ble_fix_pending() >= ble_fix_max()) { g_tx_us += micros() - t0; return; }
  const int chunk = ble_chunk();
  const uint32_t n = g_tx_len - g_tx_off < (uint32_t)chunk ? g_tx_len - g_tx_off : (uint32_t)chunk;
  uint8_t pkt[B2_MAX_NOTIFY];
  pkt[0] = g_tx_seq;
  pkt[1] = (g_tx_off == 0 ? 1 : 0) | (g_tx_off + n == g_tx_len ? 2 : 0) | (1 << 4);   // type 1 = latent frame
  memcpy(pkt + 2, g_packet + g_tx_off, n);
  if (g_data.writeValue(pkt, n + 2)) { g_tx_off += n; g_tx_seq++; g_notify_last_us = micros(); }
  else g_notify_fail++;
  g_tx_us += micros() - t0;
}
// finish the pending frame (blocking); a frame that cannot be finished in time is dropped
static void tx_flush(uint32_t timeout_ms) {
  const uint32_t t0 = millis();
  while (tx_pending()) {
    if (!BLE.connected() || millis() - t0 > timeout_ms) { g_tx_len = g_tx_off = 0; g_ble_buf_timeouts++; return; }
    tx_pump(); ble_poll();
  }
}
#else
static bool tx_pending() { return false; }
static void tx_flush(uint32_t) {}
static void tx_pump() {}
#endif
static void enc_row_hook(void*) { tx_pump(); }

static void send_bytes(uint8_t type, const uint8_t* a, uint32_t na, const uint8_t* b, uint32_t nb) {
  const uint32_t t0 = micros();
  if (ble_active()) {
#if B2_USE_BLE
    tx_flush(3000);
    const int chunk = ble_chunk();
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
  if (ble_active()) {
    ble_wait_buffer(500, true); ble_poll();
    // guard: keep serving BLE for a while after the last notification before interrupts go off (GUARD <ms>)
    const uint32_t tg = millis(); while ((uint32_t)(millis() - tg) < g_cap_guard_ms) ble_poll();
  }
#endif
  const uint32_t t0 = micros();
  // readFrame() disables interrupts and only THEN waits for the next VSYNC pulse: at 5 fps that wait alone is up
  // to 200 ms, so the radio was blocked 220-609 ms per capture. With the faster encoder (2.3x more captures per
  // minute) the BLE link started to drop (2026-12-13). Wait for the VSYNC pulse here with interrupts ON, then call
  // readFrame() inside the pulse: its own waits return at once and interrupts are off only for the readout.
  // Timeout (missed pulse, e.g. preempted by an interrupt): fall back to the plain readFrame().
  const uint32_t tw = millis();
  while (digitalRead(B2_CAM_VSYNC_PIN) == HIGH && millis() - tw < 450) {}   // leave a pulse already in progress
  while (digitalRead(B2_CAM_VSYNC_PIN) == LOW && millis() - tw < 450) {}    // start of the next pulse
  const uint32_t t1 = micros();
  Camera.readFrame(g_frame);
  g_cap_irqoff_us = micros() - t1;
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
  const uint32_t t0 = micros(), tx0 = g_tx_us;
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
  b2_latent_codes(g_latent, HW, B2_N_CH, g_models[g_model].lut, g_codes);
  g_enc_us = (t1 - t0) - (g_tx_us - tx0);   // excluding the overlapped sending of the previous frame
  g_pack_us = micros() - t1;
}

// (re)build the encoder state for model m: geometry, expanded weights (shared RAM buffer), rings (shared g_work)
static bool select_model(int m) {
  if (m < 0 || m > 1) return false;
  tx_flush(3000);
  const int fast = g_net.fast;
  b2_geometry(&g_net, g_models[m].L, g_models[m].n, CAM_H, CAM_W);
  g_net.fast = fast; g_net.now_us = now_us_cb; g_net.row_hook = enc_row_hook;
  if (g_wexp_buf) b2_prepare_weights(&g_net, g_wexp_buf, g_wexp_bytes);
  for (int l = 0; l < g_net.n; l++) { g_wexp_saved[l] = g_net.wexp[l]; if (!g_wexp_on) g_net.wexp[l] = 0; }
#if B2_STREAMING
  if (b2_bind(&g_net, g_work, sizeof(g_work)) != 0) { Serial.println("#ERR ring memory"); return false; }
#endif
  g_model = m;
  return true;
}

static int choose_k() {
  uint32_t budget = g_budget;
  if (g_bw) budget = (uint32_t)(g_bw / g_fps_target);
  if (!budget) return g_k;
  int k = (int)(budget / CHAN_BYTES);
  if (k < 1) k = 1;
  if (k > g_kmax) k = g_kmax;
  return k;
}

// pack frame header + first k channels into g_packet; returns bytes
static uint32_t pack_latent(int k) {
  tx_flush(3000);                     // g_packet may still hold the previous overlapped frame
  const uint32_t t0 = micros();
  uint8_t* h = g_packet;
  h[0] = 'B'; h[1] = '2'; h[2] = g_frame_id & 0xFF; h[3] = g_frame_id >> 8;
  h[4] = B2_N_CH; h[5] = B2_BITS; h[6] = (uint8_t)k; h[7] = (uint8_t)(1 | (g_model << 4));   // type 1, encoder id in the high nibble
  h[8] = B2_LAT_H & 0xFF; h[9] = B2_LAT_H >> 8; h[10] = B2_LAT_W & 0xFF; h[11] = B2_LAT_W >> 8;
  memcpy(h + 12, &g_cap_us, 4); memcpy(h + 16, &g_enc_us, 4);
  const int n = b2_pack(g_codes, HW, k, B2_BITS, g_packet + 20);
  g_pack_us += micros() - t0;
  g_frame_id++;
  return 20u + (uint32_t)n;
}
static void send_latent(int k) { const uint32_t len = pack_latent(k); send_bytes(1, g_packet, len, 0, 0); }
// streaming: over BLE with OVERLAP on, only queue the frame; the next encode sends it
static void stream_latent(int k) {
  const uint32_t len = pack_latent(k);
#if B2_USE_BLE
  if (g_overlap && ble_active()) { tx_start(len); return; }
#endif
  send_bytes(1, g_packet, len, 0, 0);
}

static void send_raw() {
  uint8_t h[20] = { 'B', '2', (uint8_t)(g_frame_id & 0xFF), (uint8_t)(g_frame_id >> 8), 0, 0, 0, 2,
                    CAM_H & 0xFF, CAM_H >> 8, CAM_W & 0xFF, CAM_W >> 8 };
  memcpy(h + 12, &g_cap_us, 4);
  send_bytes(2, h, 20, g_frame, sizeof(g_frame));
}

// ------------------------------------------------------------ reporting
static void print_info() {
  Serial.print("#INFO {\"model\":\""); Serial.print(g_models[g_model].tag);
  Serial.print("\",\"model_id\":"); Serial.print(g_model);
  Serial.print(",\"models\":[\""); Serial.print(g_models[0].tag); Serial.print("\",\""); Serial.print(g_models[1].tag); Serial.print("\"]");
  Serial.print(",\"reset_reason\":\"");
  { const uint32_t r = g_reset_reason;
    Serial.print(r & 2 ? "watchdog" : r & 8 ? "lockup" : r & 4 ? "soft" : r & 1 ? "pin" : r ? "other" : "power-on"); }
  Serial.print("\",\"resetreas\":"); Serial.print(g_reset_reason);
  Serial.print(",\"uptime_ms\":"); Serial.print(millis());
  Serial.print(",\"streaming\":"); Serial.print(B2_STREAMING);
  Serial.print(",\"N\":"); Serial.print(B2_N_CH); Serial.print(",\"bits\":"); Serial.print(B2_BITS);
  Serial.print(",\"lat_h\":"); Serial.print(B2_LAT_H); Serial.print(",\"lat_w\":"); Serial.print(B2_LAT_W);
  Serial.print(",\"chan_bytes\":"); Serial.print(CHAN_BYTES);
  Serial.print(",\"layers\":"); Serial.print(g_net.n);
  Serial.print(",\"enc_macs\":"); Serial.print(g_models[g_model].macs);
  Serial.print(",\"ring_bytes\":"); Serial.print(g_net.ring_bytes);
  Serial.print(",\"wexp_bytes\":"); Serial.print(g_wexp_buf ? g_wexp_bytes : 0);
  Serial.print(",\"wexp\":"); Serial.print(g_net.wexp[0] || g_net.wexp[g_net.n - 1] ? 1 : 0);
  Serial.print(",\"kmax\":"); Serial.print(g_kmax);
  Serial.print(",\"overlap\":"); Serial.print(g_overlap);
  Serial.print(",\"k\":"); Serial.print(g_k); Serial.print(",\"budget\":"); Serial.print(g_budget);
  Serial.print(",\"bw\":"); Serial.print(g_bw); Serial.print(",\"mtu\":"); Serial.print(g_mtu);
#if B2_USE_BLE
  Serial.print(",\"ble\":"); Serial.print(g_ble_ok); Serial.print(",\"ble_connected\":"); Serial.print(BLE.connected());
  Serial.print(",\"stream\":"); Serial.print(g_stream);
  Serial.print(",\"host_timeout_ms\":"); Serial.print(g_host_timeout_ms);
  Serial.print(",\"busy_max_ms\":"); Serial.print(g_busy_max_ms);
  Serial.print(",\"ble_disconnects\":"); Serial.print(g_ble_disconnects);
  Serial.print(",\"ble_forced_drops\":"); Serial.print(g_ble_forced_drops);
  Serial.print(",\"notify_fail\":"); Serial.print(g_notify_fail);
  Serial.print(",\"buf_timeouts\":"); Serial.print(g_ble_buf_timeouts);
  Serial.print(",\"hci_pending\":"); Serial.print(ble_fix_pending()); Serial.print(",\"hci_max\":"); Serial.print(ble_fix_max());
  Serial.print(",\"frame_id\":"); Serial.print(g_frame_id);
  Serial.print(",\"tx_pending\":"); Serial.print(tx_pending() ? 1 : 0);
#endif
  Serial.println("}");
}

// mode (diagnostic, 2026-12-14): 0 normal; 1 = all interrupts masked during encode (upper bound of interrupt cost);
// 2 = BLE advertising stopped during encode. Encode timed with the DWT cycle counter as well (independent of micros()).
static void profile(int mode = 0) {
  if (mode != 3) capture();   // 3 = SAME: re-encode the last captured frame
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk; DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
#if B2_USE_BLE
  if (mode == 2) BLE.stopAdvertise();
#endif
  if (mode == 1) __disable_irq();
  NRF_NVMC->ICACHECNF |= NVMC_ICACHECNF_CACHEPROFEN_Msk; NRF_NVMC->IHIT = 0; NRF_NVMC->IMISS = 0;
  const uint32_t c0 = DWT->CYCCNT;
  encode();
  const uint32_t cyc = DWT->CYCCNT - c0;
  const uint32_t ihit = NRF_NVMC->IHIT, imiss = NRF_NVMC->IMISS;
  if (mode == 1) __enable_irq();
#if B2_USE_BLE
  if (mode == 2 && !BLE.connected()) BLE.advertise();
#endif
  const uint32_t t0 = micros();
  int n = b2_pack(g_codes, HW, B2_N_CH, B2_BITS, g_packet + 20);
  const uint32_t tp = micros() - t0;
  Serial.print("#PROFILE {\"kernel\":\""); Serial.print(g_net.fast ? "fast" : "ref");
  Serial.print("\",\"icache\":"); Serial.print((NRF_NVMC->ICACHECNF & 1) ? 1 : 0);
  Serial.print(",\"cpu_hz\":"); Serial.print(SystemCoreClock);
  Serial.print(",\"capture_us\":"); Serial.print(g_cap_us);
  Serial.print(",\"capture_irqoff_us\":"); Serial.print(g_cap_irqoff_us);
  Serial.print(",\"mode\":"); Serial.print(mode);
  Serial.print(",\"encode_cyc_ms\":"); Serial.print(cyc / (SystemCoreClock / 1000));
  { uint32_t h = 2166136261u; for (int i = 0; i < HW * B2_N_CH; i++) h = (h ^ (uint8_t)g_latent[i]) * 16777619u;
    uint32_t hf = 2166136261u; for (int i = 0; i < CAM_W * CAM_H * 2; i++) hf = (hf ^ g_frame[i]) * 16777619u;
    Serial.print(",\"latent_hash\":"); Serial.print(h); Serial.print(",\"frame_hash\":"); Serial.print(hf); }
  Serial.print(",\"icache_hit\":"); Serial.print(ihit); Serial.print(",\"icache_miss\":"); Serial.print(imiss);
  Serial.print(",\"encode_us\":"); Serial.print(g_enc_us);
  for (int l = 0; l < g_net.n; l++) { Serial.print(",\"layer"); Serial.print(l); Serial.print("_us\":"); Serial.print(g_net.layer_us[l]); }
  Serial.print(",\"codes_us\":"); Serial.print(g_pack_us);
  Serial.print(",\"pack_all_us\":"); Serial.print(tp);
  Serial.print(",\"payload_all\":"); Serial.print(n);
  Serial.print(",\"macs\":"); Serial.print(g_models[g_model].macs);
  Serial.print(",\"cycles_per_mac\":"); Serial.print((float)g_enc_us * (SystemCoreClock / 1e6f) / (float)g_models[g_model].macs, 3);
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
  else if (!strcmp(line, "PROFILE")) profile(!strcmp(arg, "IRQOFF") ? 1 : !strcmp(arg, "NOADV") ? 2 : !strcmp(arg, "SAME") ? 3 : 0);
  else if (!strcmp(line, "STREAM")) { g_stream = atoi(arg) != 0; Serial.println("#OK"); }
  else if (!strcmp(line, "SNAP")) { capture(); encode(); send_latent(B2_N_CH); }
  else if (!strcmp(line, "RAW")) { capture(); send_raw(); }
  else if (!strcmp(line, "BOTH")) { capture(); send_raw(); encode(); send_latent(B2_N_CH); }
  else if (!strcmp(line, "K")) { g_k = constrain(atoi(arg), 1, B2_N_CH); g_budget = 0; g_bw = 0; Serial.println("#OK"); }
  else if (!strcmp(line, "KMAX")) { g_kmax = constrain(atoi(arg), 1, B2_N_CH); Serial.print("#OK kmax="); Serial.println(g_kmax); }
  else if (!strcmp(line, "OVERLAP")) { g_overlap = atoi(arg) != 0; Serial.print("#OK overlap="); Serial.println(g_overlap); }
  else if (!strcmp(line, "WEXP")) {
    const bool on = atoi(arg) != 0;
    g_wexp_on = on;
    for (int l = 0; l < g_net.n; l++) g_net.wexp[l] = on ? g_wexp_saved[l] : 0;
    Serial.print("#OK wexp="); Serial.println(on && g_wexp_buf ? 1 : 0);
  }
  else if (!strcmp(line, "ENC")) {   // 0 = main encoder (s222), 1 = fast encoder (p8)
#if B2_STREAMING
    if (select_model(atoi(arg))) { Serial.print("#OK enc="); Serial.print(g_model); Serial.print(" "); Serial.println(g_models[g_model].tag); }
    else Serial.println("#ERR ENC 0|1");
#else
    Serial.println("#ERR ENC needs B2_STREAMING");
#endif
  }
  else if (!strcmp(line, "BUDGET")) { g_budget = (uint32_t)atol(arg); g_bw = 0; Serial.print("#OK k="); Serial.println(choose_k()); }
  else if (!strcmp(line, "BW")) { g_bw = (uint32_t)atol(arg); Serial.print("#OK k="); Serial.println(choose_k()); }
  else if (!strcmp(line, "FPS")) { g_fps_target = atof(arg); if (g_fps_target <= 0) g_fps_target = 1; Serial.println("#OK"); }
  else if (!strcmp(line, "LINK")) { g_link = !strcmp(arg, "ble") ? 1 : (!strcmp(arg, "serial") ? 2 : 0); Serial.println("#OK"); }
  else if (!strcmp(line, "MTU")) { g_mtu = constrain(atoi(arg), 23, B2_MAX_NOTIFY + 3); Serial.println("#OK"); }
  else if (!strcmp(line, "TPUT")) throughput((uint32_t)atol(arg));
#if B2_USE_BLE
  else if (!strcmp(line, "DISC")) { ble_force_drop("DISC"); Serial.println("#OK disc"); }
  else if (!strcmp(line, "GUARD")) { g_cap_guard_ms = (uint32_t)atol(arg); Serial.print("#OK guard_ms="); Serial.println(g_cap_guard_ms); }
  else if (!strcmp(line, "HBTIMEOUT")) { g_host_timeout_ms = (uint32_t)atol(arg); Serial.print("#OK host_timeout_ms="); Serial.println(g_host_timeout_ms); }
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
  g_reset_reason = NRF_POWER->RESETREAS; NRF_POWER->RESETREAS = 0xFFFFFFFFu;   // read, then clear (write-1-to-clear)
#if B2_HW_WATCHDOG_MS
  // hardware watchdog (2026-12-14): a crash or hang resets the board instead of leaving it dead on USB/BLE.
  // Kicked in loop() and ble_poll(); the longest legitimate stretch without a kick is a KERNEL ref encode (~10 s).
  NRF_WDT->CONFIG = 1;                                        // keep counting while the CPU sleeps
  NRF_WDT->CRV = (uint32_t)((uint64_t)B2_HW_WATCHDOG_MS * 32768u / 1000u);
  NRF_WDT->RREN = 1; NRF_WDT->TASKS_START = 1;
#endif
  mem_paint_stack();
  NRF_NVMC->ICACHECNF = NVMC_ICACHECNF_CACHEEN_Msk;   // nRF52840 flash instruction/data cache (off at reset)
  Serial.begin(B2_SERIAL_BAUD);
  const uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) {}
  // one expanded-weight buffer, sized for the larger of the two encoders (re-filled on ENC)
  for (int m = 0; m < 2; m++) {
    b2_geometry(&g_net, g_models[m].L, g_models[m].n, CAM_H, CAM_W);
    const uint32_t b = b2_wexp_bytes(&g_net);
    if (b > g_wexp_bytes) g_wexp_bytes = b;
  }
  if (g_wexp_bytes) g_wexp_buf = (uint32_t*)malloc(g_wexp_bytes);
  g_net.fast = 1;
#if B2_STREAMING
  select_model(B2_DEFAULT_MODEL);
#else
  select_model(0);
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
  wdt_kick();
  serial_tick();
#if B2_USE_BLE
  if (g_ble_ok) {
    ble_poll();
    // host-silence watchdog: a connected host that sent neither a command nor a heartbeat for longer than
    // base + the longest stretch we did not poll is gone (crashed / killed while Windows keeps the link open):
    // drop the link ourselves so a new host can connect. Checked right after a poll, so writes that arrived during
    // the last busy stretch have already been counted.
    if (g_host_timeout_ms && BLE.connected() &&
        (uint32_t)(millis() - g_last_rx_ms) > g_host_timeout_ms + g_busy_max_ms) {
      Serial.print("#BLE host silent for "); Serial.print(millis() - g_last_rx_ms);
      Serial.print(" ms (limit "); Serial.print(g_host_timeout_ms); Serial.print(" + busy ");
      Serial.print(g_busy_max_ms); Serial.println(" ms)");
      ble_force_drop("host silent");
#if B2_RESET_AFTER_SILENT_DROP
      // After a radio-level link loss the controller was left unusable 3 times out of 3 (2026-12-13): it refused
      // to advertise, or claimed to advertise but was invisible to scans, until a reset. A clean boot advertises
      // within ~2-3 s, so reset instead of trying to repair it in place.
      Serial.println("#BLE reset after silent-host drop"); Serial.flush(); delay(50);
      NVIC_SystemReset();
#endif
    }
    // Advertising upkeep. ArduinoBLE does not always resume advertising after a drop, and twice (2026-12-13) the
    // controller either refused (rc=0: it still held a link the host stack had forgotten) or claimed to advertise
    // but was invisible to scans; only a reset helped. So: re-advertise after every drop (after letting the
    // controller finish the disconnect), refresh advertising every B2_ADV_REFRESH_MS while nobody is connected,
    // and if the controller refuses B2_ADV_MAX_FAILS times in a row, reset the board (boot ~2 s, host reconnects).
    static uint32_t s_adv_ms = 0; static uint8_t s_adv_fails = 0;
    const bool refresh = !BLE.connected() && (uint32_t)(millis() - s_adv_ms) > B2_ADV_REFRESH_MS;
    if ((g_readvertise || refresh) && !BLE.connected()) {
      const bool after_drop = g_readvertise;
      g_readvertise = false; g_stream = false;  // stop streaming until a host reconnects and asks again
      if (after_drop) { const uint32_t t0 = millis(); while (millis() - t0 < 300) ble_poll(); }
      BLE.stopAdvertise();
      int rc = BLE.advertise();
      if (!rc) {                                // controller refused: it still has a stale connection
        ble_fix_drop_all();
        const uint32_t t0 = millis(); while (millis() - t0 < 300) ble_poll();
        ble_fix_reset();
        rc = BLE.advertise();
      }
      s_adv_ms = millis();
      s_adv_fails = rc ? 0 : s_adv_fails + 1;
      if (after_drop || !rc) { Serial.print("#BLE advertising again rc="); Serial.println(rc); }
      if (s_adv_fails >= B2_ADV_MAX_FAILS) {
        Serial.println("#BLE controller keeps refusing to advertise -> board reset"); Serial.flush(); delay(50);
        NVIC_SystemReset();
      }
    }
    while (g_cmd_tail != g_cmd_head) {   // commands queued by on_ctrl_written
      char buf[65]; memcpy(buf, g_cmdq[g_cmd_tail], sizeof(buf)); g_cmd_tail = (g_cmd_tail + 1) & 7;
      handle(buf);
    }
  }
#endif
  if (!g_stream && tx_pending()) tx_flush(3000);   // stream stopped: deliver the last queued frame
  if (g_stream) {
    const uint32_t t0 = millis();
    capture();                // nothing is sent while readFrame() has interrupts off
    encode();                 // sends the previous frame from the row hook (OVERLAP)
    tx_flush(3000);           // ... and finishes it if the encode was shorter than the transmission
    const int k = choose_k();
    stream_latent(k);
    if (g_bw) {   // emulate a link of g_bw bytes/s: hold the next frame until this one "arrived"
      const uint32_t need_ms = (uint32_t)(1000.0f * (20 + k * CHAN_BYTES) / g_bw);
      while (millis() - t0 < need_ms) {
#if B2_USE_BLE
        if (g_ble_ok) { ble_poll(); tx_pump(); }
#endif
        serial_tick();
      }
    }
  }
}
