/*
 * AI624 B1 — Teach-a-Gesture: on-device continual learning under 256 KB.
 * Board: Arduino Nano 33 BLE Sense (original, LSM9DS1). Core: Arduino Mbed OS Nano Boards.
 *
 * Everything (IMU capture, segmentation, preprocessing, int8 inference, float
 * back-propagation, SGD+momentum, replay) runs here; the host only sends the
 * label of the gesture being taught and displays results.
 *
 * Serial protocol (115200, newline terminated) — see README_B1.md:
 *   PING | INFO | MEM | PROFILE
 *   CFG split=3 bits=8 policy=2 evict=1 steps=60 lr=0.0003 bnew=4 brep=12 aug=1 imprint=1 seed=1234
 *   RESET                      back to the pre-trained model (same CFG)
 *   TEACH <cls>                live: perform the gesture 5 times, then the board trains
 *   CANCEL                     abort teaching
 *   LIVE 0|1                   print a line per recognised live gesture (default 1)
 *   STREAM 0|1                 print raw IMU samples (calibration / logging)
 *   SEG on off on_ms off_ms [refract_ms min_ms teach_min_ms teach_gap_ms]   segmentation thresholds (ms)
 *   AXIS ax ay az gx gy gz     signed 1-based axis map into the 6DMG convention
 *   GBIAS gx gy gz             gyro zero-rate offset in deg/s (board frame), subtracted before mapping
 *   X <hex>                    inference on an injected preprocessed int8 input (C*T bytes)
 *   XB <hex>                   same, pure int8 baseline path
 *   TEACHX <cls> <hex>         add an injected teaching example
 *   TRAIN <cls>                train on the injected examples
 */
#include <Arduino.h>
#include <Arduino_LSM9DS1.h>
#include "config.h"
#include "mem_stats.h"
#include "src/b1/b1_learner.h"
#include "src/b1/model_blob.h"

static b1_model_t g_model;
static b1_cfg_t g_cfg;
static b1_mem_t g_mem;
#if B1_ENABLE_LEARNER
__attribute__((aligned(4))) static uint8_t g_learn_arena[B1_LEARN_BUDGET];
#endif

// capture buffers (inference memory, outside the learning budget)
static float g_seq[SEG_MAX_LEN][6];
static float g_pre[SEG_PREROLL][6];
static float g_resample_scratch[6 * 64];
static int8_t g_input[6 * 64];
static char g_line[2 * 6 * 64 + 64];
static int g_line_len = 0;

static int g_axis[6] = { 0 };
static float g_gbias[3] = GYRO_BIAS_DPS;   // deg/s, board frame
static float g_on_thr = SEG_ON_THR, g_off_thr = SEG_OFF_THR;
static uint32_t g_on_ms = SEG_ON_MS, g_off_ms = SEG_OFF_MS, g_refract_ms = SEG_REFRACT_MS, g_min_ms = SEG_MIN_MS;
static uint32_t g_teach_min_ms = SEG_TEACH_MIN_MS, g_teach_gap_ms = SEG_TEACH_GAP_MS;
static bool g_teach_wait = false;          // between teaching examples: user returns to the start position
static uint32_t g_teach_wait_t0 = 0, g_still_since = 0;
static bool g_still = false;
static bool g_live = true, g_stream = false;
static int g_teach_cls = -1, g_teach_n = 0;
static int g_model_ok = -99, g_cfg_rc = -99;

// ---------------------------------------------------------------- timing
static void dwt_init() {
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}
static inline uint32_t cycles() { return DWT->CYCCNT; }
static uint32_t now_us_cb(void) { return micros(); }

// ---------------------------------------------------------------- helpers
static int hexval(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}
static bool parse_hex(const char* s, int8_t* out, int n) {
  for (int i = 0; i < n; i++) {
    int h = hexval(s[2 * i]), l = hexval(s[2 * i + 1]);
    if (h < 0 || l < 0) return false;
    out[i] = (int8_t)((h << 4) | l);
  }
  return true;
}
static const char* gname(int c) { return (c >= 0 && c < g_model.n_out) ? g_model.names + c * B1_NAME_LEN : "?"; }

static void print_mem_plan() {
  Serial.print("PLAN {\"rc\":"); Serial.print(g_cfg_rc);
  Serial.print(",\"budget\":"); Serial.print(g_mem.budget);
  Serial.print(",\"params_w\":"); Serial.print(g_mem.params_w);
  Serial.print(",\"params_g\":"); Serial.print(g_mem.params_g);
  Serial.print(",\"params_v\":"); Serial.print(g_mem.params_v);
  Serial.print(",\"acts\":"); Serial.print(g_mem.acts);
  Serial.print(",\"new_raw\":"); Serial.print(g_mem.new_raw);
  Serial.print(",\"replay\":"); Serial.print(g_mem.replay);
  Serial.print(",\"used\":"); Serial.print(g_mem.used);
  Serial.print(",\"entry_bytes\":"); Serial.print(g_mem.entry_bytes);
  Serial.print(",\"capacity\":"); Serial.print(g_mem.capacity);
  Serial.print(",\"filled\":"); Serial.print(g_mem.filled);
  Serial.print(",\"n_trainable\":"); Serial.print(g_mem.n_trainable);
  Serial.print(",\"latent_n\":"); Serial.print(g_mem.latent_n);
  Serial.print(",\"required_min\":"); Serial.print(g_mem.required_min);
  Serial.println("}");
}

static void do_configure() {
#if B1_ENABLE_LEARNER
  uint32_t t0 = micros();
  g_cfg_rc = b1_configure(&g_model, &g_cfg, g_learn_arena, B1_LEARN_BUDGET, &g_mem);
  Serial.print("CFGDONE us="); Serial.println(micros() - t0);
  print_mem_plan();
#else
  Serial.println("CFGDONE learner disabled (B1_ENABLE_LEARNER=0)");
#endif
}

static void print_info() {
  Serial.print("INFO {\"model\":\""); Serial.print(B1_MODEL_TAG);
  Serial.print("\",\"parse\":"); Serial.print(g_model_ok);
  Serial.print(",\"n_conv\":"); Serial.print(g_model.n_conv);
  Serial.print(",\"C\":"); Serial.print(g_model.C);
  Serial.print(",\"T\":"); Serial.print(g_model.T);
  Serial.print(",\"n_base\":"); Serial.print(g_model.n_base);
  Serial.print(",\"n_pool\":"); Serial.print(g_model.n_pool);
  Serial.print(",\"blob\":"); Serial.print(B1_MODEL_BLOB_LEN);
  Serial.print(",\"learner\":"); Serial.print(B1_ENABLE_LEARNER);
  Serial.print(",\"budget\":"); Serial.print((uint32_t)B1_LEARN_BUDGET);
  Serial.print(",\"split\":"); Serial.print(g_cfg.split);
  Serial.print(",\"bits\":"); Serial.print(g_cfg.bits);
  Serial.print(",\"policy\":"); Serial.print(g_cfg.policy);
  Serial.print(",\"evict\":"); Serial.print(g_cfg.evict);
  Serial.print(",\"steps\":"); Serial.print(g_cfg.steps);
  Serial.print(",\"lr\":"); Serial.print(g_cfg.lr, 6);
  Serial.print(",\"margin\":"); Serial.print(g_cfg.imprint_margin, 3);
  Serial.print(",\"imu_hz\":"); Serial.print(IMU.accelerationSampleRate());
  Serial.print(",\"axis\":["); for (int i = 0; i < 6; i++) { Serial.print(g_axis[i]); if (i < 5) Serial.print(","); }
  Serial.print("],\"seg\":["); Serial.print(g_on_thr); Serial.print(","); Serial.print(g_off_thr);
  Serial.print(","); Serial.print(g_on_ms); Serial.print(","); Serial.print(g_off_ms);
  Serial.print(","); Serial.print(g_refract_ms); Serial.print(","); Serial.print(g_min_ms);
  Serial.print(","); Serial.print(g_teach_min_ms); Serial.print(","); Serial.print(g_teach_gap_ms);
  Serial.print("],\"known\":[");
#if B1_ENABLE_LEARNER
  const uint8_t* k = b1_known_mask(); bool first = true;
  for (int j = 0; j < g_model.n_out; j++) if (k[j]) { if (!first) Serial.print(","); Serial.print(j); first = false; }
#endif
  Serial.println("]}");
}

// per-layer latency of the int8 network (task 1 operator profile)
static void profile() {
  const int8_t* cur = g_model.pool_data;   // a real input from the exemplar pool
  static int8_t a[2048], b[2048];
  int8_t* bufs[2] = { a, b }; int w = 0;
  Serial.print("PROFILE {\"cpu_hz\":"); Serial.print(SystemCoreClock);
  for (int i = 0; i < g_model.n_conv; i++) {
    uint32_t c0 = cycles();
    nm_qconv1d(&g_model.conv[i], cur, g_model.len_in[i], bufs[w]);
    uint32_t c1 = cycles();
    Serial.print(",\"conv"); Serial.print(i + 1); Serial.print("_us\":"); Serial.print((c1 - c0) / (SystemCoreClock / 1000000.0f), 1);
    cur = bufs[w]; w ^= 1;
  }
  float logits[B1_MAX_OUT];
  uint32_t c0 = cycles();
  b1_predict_int8_baseline(&g_model, g_model.pool_data, logits);
  uint32_t c1 = cycles();
  Serial.print(",\"int8_total_us\":"); Serial.print((c1 - c0) / (SystemCoreClock / 1000000.0f), 1);
#if B1_ENABLE_LEARNER
  c0 = cycles();
  b1_predict(g_model.pool_data, logits);
  c1 = cycles();
  Serial.print(",\"adapted_total_us\":"); Serial.print((c1 - c0) / (SystemCoreClock / 1000000.0f), 1);
#endif
  // preprocessing of a typical 1 s gesture
  for (int i = 0; i < 119; i++) for (int c = 0; c < 6; c++) g_seq[i][c] = 0.1f * c + 0.01f * i;
  c0 = cycles();
  b1_preprocess(&g_model, &g_seq[0][0], 119, g_resample_scratch, g_input);
  c1 = cycles();
  Serial.print(",\"preprocess_us\":"); Serial.print((c1 - c0) / (SystemCoreClock / 1000000.0f), 1);
  Serial.println("}");
}

static void print_prediction(const char* tag, int pred, const float* logits, uint32_t extra_us0, uint32_t extra_us1) {
  // softmax prob of the prediction over known classes
  float mx = -1e30f, sum = 0.0f;
#if B1_ENABLE_LEARNER
  const uint8_t* k = b1_known_mask();
#else
  uint8_t k[B1_MAX_OUT]; for (int j = 0; j < B1_MAX_OUT; j++) k[j] = j < g_model.n_base;
#endif
  for (int j = 0; j < g_model.n_out; j++) if (k[j] && logits[j] > mx) mx = logits[j];
  for (int j = 0; j < g_model.n_out; j++) if (k[j]) sum += expf(logits[j] - mx);
  Serial.print(tag); Serial.print(" pred="); Serial.print(pred);
  Serial.print(" name="); Serial.print(gname(pred));
  Serial.print(" p="); Serial.print(1.0f / sum, 3);
  Serial.print(" t_pre_us="); Serial.print(extra_us0);
  Serial.print(" t_inf_us="); Serial.print(extra_us1);
}

static void print_train_stats(int cls, const b1_train_stats_t& st, int rc) {
  Serial.print("TRAINED cls="); Serial.print(cls); Serial.print(" name="); Serial.print(gname(cls));
  Serial.print(" rc="); Serial.print(rc);
  Serial.print(" total_ms="); Serial.print(st.t_total_us / 1000.0f, 1);
  Serial.print(" prefix_ms="); Serial.print(st.t_prefix_us / 1000.0f, 1);
  Serial.print(" fwd_bwd_ms="); Serial.print(st.t_fwd_bwd_us / 1000.0f, 1);
  Serial.print(" update_ms="); Serial.print(st.t_update_us / 1000.0f, 1);
  Serial.print(" insert_ms="); Serial.print(st.t_insert_us / 1000.0f, 1);
  Serial.print(" loss="); Serial.print(st.last_loss, 4);
#if B1_ENABLE_LEARNER
  Serial.print(" buffer="); Serial.print(b1_mem()->filled);
  Serial.print(" cls_entries="); Serial.print(b1_buffer_count_class(cls));
#endif
  Serial.println();
}

// ---------------------------------------------------------------- gesture handling
static void on_gesture(int n, uint32_t seg_end_us, uint32_t dur_ms) {
  uint32_t t0 = micros();
  b1_preprocess(&g_model, &g_seq[0][0], n, g_resample_scratch, g_input);
  uint32_t t1 = micros();
#if B1_ENABLE_LEARNER
  if (g_teach_cls >= 0) {
    if (dur_ms < g_teach_min_ms) {   // a bump (e.g. picking the board up), not a gesture: not counted
      Serial.print("SEGREJECT len="); Serial.print(n); Serial.print(" dur_ms="); Serial.print(dur_ms);
      Serial.println(" (too short to teach)");
      return;
    }
    int k = b1_add_example(g_teach_cls, g_input);
    g_teach_n++;
    Serial.print("TEACHING cls="); Serial.print(g_teach_cls); Serial.print(" example="); Serial.print(g_teach_n);
    Serial.print("/"); Serial.print(B1_N_TEACH); Serial.print(" len="); Serial.print(n);
    Serial.print(" dur_ms="); Serial.print(dur_ms); Serial.print(" rc="); Serial.println(k);
    if (g_teach_n < B1_N_TEACH) {     // give the user time to return: the return stroke is not an example
      g_teach_wait = true; g_teach_wait_t0 = micros();
    }
    if (g_teach_n >= B1_N_TEACH) {
      b1_train_stats_t st; memset(&st, 0, sizeof(st));
      int rc = b1_train_class(g_teach_cls, &st);
      print_train_stats(g_teach_cls, st, rc);
      mem_print_json(Serial, "after_train");
      g_teach_cls = -1; g_teach_n = 0;
    }
    return;
  }
  float logits[B1_MAX_OUT];
  int pred = b1_predict(g_input, logits);
#else
  float logits[B1_MAX_OUT];
  int pred = b1_predict_int8_baseline(&g_model, g_input, logits);
#endif
  uint32_t t2 = micros();
  if (g_live) {
    print_prediction("G", pred, logits, t1 - t0, t2 - t1);
    Serial.print(" len="); Serial.print(n);
    Serial.print(" dur_ms="); Serial.print(dur_ms);
    Serial.print(" t_end_detect_ms="); Serial.print(g_off_ms);
    Serial.print(" t_end_to_label_us="); Serial.println(micros() - seg_end_us);
  }
}

// segmentation state machine (times from micros(), independent of the IMU rate)
static int g_seg_state = 0, g_seg_len = 0, g_pre_n = 0, g_pre_head = 0, g_quiet_n = 0;
static uint32_t g_on_since = 0, g_quiet_since = 0, g_seg_t0 = 0, g_last_end = 0;
static bool g_above = false, g_quiet = false, g_any_end = false;

static void imu_tick() {
  if (!IMU.accelerationAvailable() || !IMU.gyroscopeAvailable()) return;
  float in[6];
  IMU.readAcceleration(in[0], in[1], in[2]);
  IMU.readGyroscope(in[3], in[4], in[5]);
  const uint32_t t = micros();
  if (g_stream) {
    Serial.print("I "); Serial.print(t);
    for (int i = 0; i < 6; i++) { Serial.print(" "); Serial.print(in[i], 4); }
    Serial.println();
  }
  // map into the 6DMG convention: acc in g (clamped like the Wii), gyro in rad/s
  float v[6];
  for (int i = 0; i < 3; i++) {
    int a = g_axis[i]; float x = in[abs(a) - 1] * (a < 0 ? -1.0f : 1.0f);
    v[i] = x > ACC_CLAMP_G ? ACC_CLAMP_G : (x < -ACC_CLAMP_G ? -ACC_CLAMP_G : x);
    int g = g_axis[3 + i];
    v[3 + i] = (in[3 + abs(g) - 1] - g_gbias[abs(g) - 1]) * (g < 0 ? -1.0f : 1.0f) * 0.01745329252f;
  }
  const float gyro = sqrtf(v[3] * v[3] + v[4] * v[4] + v[5] * v[5]);
  const float accn = sqrtf(in[0] * in[0] + in[1] * in[1] + in[2] * in[2]);
  const float e = gyro + 2.0f * fabsf(accn - 1.0f);

  if (e < g_off_thr) { if (!g_still) { g_still = true; g_still_since = t; } } else g_still = false;
  if (g_teach_wait && g_seg_state == 0 && (t - g_teach_wait_t0) >= g_teach_gap_ms * 1000u &&
      g_still && (t - g_still_since) >= 300000u) {
    g_teach_wait = false;
    Serial.print("TEACHREADY cls="); Serial.print(g_teach_cls); Serial.print(" next=");
    Serial.print(g_teach_n + 1); Serial.print("/"); Serial.println(B1_N_TEACH);
  }

  if (g_seg_state == 0) {
    memcpy(g_pre[g_pre_head], v, sizeof(v));
    g_pre_head = (g_pre_head + 1) % SEG_PREROLL;
    if (g_pre_n < SEG_PREROLL) g_pre_n++;
    const bool refractory = g_teach_wait || (g_any_end && (t - g_last_end) < g_refract_ms * 1000u);
    if (e > g_on_thr && !refractory) {
      if (!g_above) { g_above = true; g_on_since = t; }
    } else g_above = false;
    if (g_above && (t - g_on_since) >= g_on_ms * 1000u) {
      // start: copy pre-roll (oldest first)
      g_seg_len = 0;
      for (int i = 0; i < g_pre_n; i++) {
        int idx = (g_pre_head - g_pre_n + i + SEG_PREROLL) % SEG_PREROLL;
        memcpy(g_seq[g_seg_len++], g_pre[idx], sizeof(v));
      }
      g_seg_state = 1; g_above = false; g_quiet = false; g_quiet_n = 0;
      g_seg_t0 = g_on_since;
    }
  } else {
    if (g_seg_len < SEG_MAX_LEN) memcpy(g_seq[g_seg_len++], v, sizeof(v));
    if (e < g_off_thr) {
      if (!g_quiet) { g_quiet = true; g_quiet_since = t; g_quiet_n = 0; }
      g_quiet_n++;
    } else g_quiet = false;
    const bool ended = g_quiet && (t - g_quiet_since) >= g_off_ms * 1000u;
    if (ended || g_seg_len >= SEG_MAX_LEN) {
      int n = g_seg_len - (ended ? g_quiet_n : 0);   // drop the quiet tail
      const uint32_t end_t = ended ? g_quiet_since : t;
      const uint32_t dur_ms = (end_t - g_seg_t0) / 1000u;
      g_seg_state = 0; g_quiet = false; g_pre_n = 0;
      g_last_end = t; g_any_end = true;
      if (ended && dur_ms >= g_min_ms && n >= 8) {
        on_gesture(n, t, dur_ms);
      } else if (g_live) {
        Serial.print("SEGREJECT len="); Serial.print(g_seg_len);
        Serial.print(" dur_ms="); Serial.print(dur_ms);
        Serial.println(ended ? " (too short)" : " (too long)");
      }
    }
  }
}

// ---------------------------------------------------------------- commands
static void cmd_cfg(char* args) {
  char* tok = strtok(args, " ");
  while (tok) {
    char* eq = strchr(tok, '=');
    if (eq) {
      *eq = 0; const char* k = tok; const char* v = eq + 1;
      if (!strcmp(k, "split")) g_cfg.split = atoi(v);
      else if (!strcmp(k, "bits")) g_cfg.bits = atoi(v);
      else if (!strcmp(k, "policy")) g_cfg.policy = atoi(v);
      else if (!strcmp(k, "evict")) g_cfg.evict = atoi(v);
      else if (!strcmp(k, "steps")) g_cfg.steps = atoi(v);
      else if (!strcmp(k, "bnew")) g_cfg.b_new = atoi(v);
      else if (!strcmp(k, "brep")) g_cfg.b_rep = atoi(v);
      else if (!strcmp(k, "aug")) g_cfg.aug = atoi(v);
      else if (!strcmp(k, "imprint")) g_cfg.imprint = atoi(v);
      else if (!strcmp(k, "lr")) g_cfg.lr = atof(v);
      else if (!strcmp(k, "mom")) g_cfg.momentum = atof(v);
      else if (!strcmp(k, "seed")) g_cfg.seed = (uint32_t)atol(v);
      else if (!strcmp(k, "cap")) g_cfg.cap_limit = atoi(v);
      else if (!strcmp(k, "margin")) g_cfg.imprint_margin = (float)atof(v);
    }
    tok = strtok(0, " ");
  }
  do_configure();
}

static void handle_line(char* line) {
  char* sp = strchr(line, ' ');
  char* args = sp ? sp + 1 : line + strlen(line);
  if (sp) *sp = 0;
  const int nin = g_model.C * g_model.T;
  if (!strcmp(line, "PING")) Serial.println("PONG");
  else if (!strcmp(line, "INFO")) print_info();
  else if (!strcmp(line, "MEM")) { mem_print_json(Serial, "now"); print_mem_plan(); }
  else if (!strcmp(line, "PROFILE")) profile();
  else if (!strcmp(line, "CFG")) cmd_cfg(args);
  else if (!strcmp(line, "RESET")) do_configure();
  else if (!strcmp(line, "LIVE")) { g_live = atoi(args) != 0; Serial.println("OK"); }
  else if (!strcmp(line, "STREAM")) { g_stream = atoi(args) != 0; Serial.println("OK"); }
  else if (!strcmp(line, "SEG")) {
    float on, off; unsigned long a = g_on_ms, b = g_off_ms, c = g_refract_ms, d = g_min_ms, e = g_teach_min_ms;
    unsigned long f = g_teach_gap_ms;
    if (sscanf(args, "%f %f %lu %lu %lu %lu %lu %lu", &on, &off, &a, &b, &c, &d, &e, &f) >= 4) {
      g_on_thr = on; g_off_thr = off; g_on_ms = a; g_off_ms = b; g_refract_ms = c; g_min_ms = d;
      g_teach_min_ms = e; g_teach_gap_ms = f;
      Serial.println("OK");
    } else Serial.println("ERR SEG on off on_ms off_ms [refract_ms min_ms teach_min_ms teach_gap_ms]");
  } else if (!strcmp(line, "GBIAS")) {
    float b[3]; char* p = args; char* e = nullptr; int n = 0;
    for (; n < 3; n++) { b[n] = strtof(p, &e); if (e == p) break; p = e; }
    if (n == 3) { memcpy(g_gbias, b, sizeof(b)); Serial.println("OK"); }
    else Serial.println("ERR GBIAS gx gy gz");
  } else if (!strcmp(line, "AXIS")) {
    int a[6]; if (sscanf(args, "%d %d %d %d %d %d", &a[0], &a[1], &a[2], &a[3], &a[4], &a[5]) == 6) {
      memcpy(g_axis, a, sizeof(a)); Serial.println("OK");
    } else Serial.println("ERR axis");
  } else if (!strcmp(line, "X") || !strcmp(line, "XB")) {
    if (!parse_hex(args, g_input, nin)) { Serial.println("ERR hex"); return; }
    float logits[B1_MAX_OUT];
    uint32_t c0 = cycles();
#if B1_ENABLE_LEARNER
    int pred = !strcmp(line, "X") ? b1_predict(g_input, logits) : b1_predict_int8_baseline(&g_model, g_input, logits);
#else
    int pred = b1_predict_int8_baseline(&g_model, g_input, logits);
#endif
    uint32_t c1 = cycles();
    Serial.print("P "); Serial.print(pred); Serial.print(" us="); Serial.print((c1 - c0) / (SystemCoreClock / 1000000.0f), 1);
    for (int j = 0; j < g_model.n_out; j++) { Serial.print(" "); Serial.print(logits[j], 4); }
    Serial.println();
#if B1_ENABLE_LEARNER
  } else if (!strcmp(line, "TEACHX")) {
    int cls = atoi(args); char* h = strchr(args, ' ');
    if (!h || !parse_hex(h + 1, g_input, nin)) { Serial.println("ERR hex"); return; }
    Serial.print("ADDED "); Serial.println(b1_add_example(cls, g_input));
  } else if (!strcmp(line, "TRAIN")) {
    int cls = atoi(args);
    b1_train_stats_t st; memset(&st, 0, sizeof(st));
    int rc = b1_train_class(cls, &st);
    print_train_stats(cls, st, rc);
  } else if (!strcmp(line, "TEACH")) {
    g_teach_cls = atoi(args); g_teach_n = 0; g_teach_wait = false;
    Serial.print("TEACHMODE cls="); Serial.print(g_teach_cls); Serial.print(" name="); Serial.print(gname(g_teach_cls));
    Serial.print(" perform "); Serial.print(B1_N_TEACH); Serial.println(" times");
  } else if (!strcmp(line, "CANCEL")) {
    g_teach_cls = -1; g_teach_n = 0; g_teach_wait = false; Serial.println("OK");
#endif
  } else if (line[0]) {
    Serial.print("ERR unknown "); Serial.println(line);
  }
}

static void serial_tick() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') { g_line[g_line_len] = 0; handle_line(g_line); g_line_len = 0; }
    else if (g_line_len < (int)sizeof(g_line) - 1) g_line[g_line_len++] = c;
  }
}

void setup() {
  mem_paint_stack();
  Serial.begin(SERIAL_BAUD);
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 4000) {}
  dwt_init();
  b1_set_clock(now_us_cb);
  const int acc_def[3] = AXIS_ACC_DEFAULT, gyr_def[3] = AXIS_GYRO_DEFAULT;
  for (int i = 0; i < 3; i++) { g_axis[i] = acc_def[i]; g_axis[3 + i] = gyr_def[i]; }
  if (!IMU.begin()) Serial.println("ERR IMU init failed");
  g_model_ok = b1_model_parse(&g_model, B1_MODEL_BLOB, B1_MODEL_BLOB_LEN);
  b1_cfg_default(&g_cfg);
  g_cfg.split = B1_DEF_SPLIT; g_cfg.bits = B1_DEF_BITS; g_cfg.policy = B1_DEF_POLICY;
  g_cfg.evict = B1_DEF_EVICT; g_cfg.steps = B1_DEF_STEPS; g_cfg.lr = B1_DEF_LR;
  Serial.println("B1 Teach-a-Gesture ready");
  do_configure();
  print_info();
  mem_print_json(Serial, "boot");
}

void loop() {
  serial_tick();
  imu_tick();
}
