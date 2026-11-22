/* Host-side shim: exposes the firmware's learner (same .c files) to Python. */
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../../firmware/b1_gesture/src/b1/b1_learner.h"

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

static b1_model_t g_model;
static uint8_t* g_blob = 0;
static uint8_t* g_arena = 0;
static uint32_t g_arena_size = 0;

static uint32_t host_clock(void) { return (uint32_t)((double)clock() * 1e6 / CLOCKS_PER_SEC); }

API int h_load(const uint8_t* blob, int len) {
  free(g_blob);
  g_blob = (uint8_t*)malloc((size_t)len + 16);
  memcpy(g_blob, blob, (size_t)len);
  b1_set_clock(host_clock);
  return b1_model_parse(&g_model, g_blob, (size_t)len);
}

API int h_info(int* out) {
  out[0] = g_model.n_conv; out[1] = g_model.C; out[2] = g_model.T;
  out[3] = g_model.n_out; out[4] = g_model.n_base; out[5] = g_model.n_pool;
  for (int i = 0; i < g_model.n_conv; i++) {
    out[6 + 3 * i] = g_model.conv[i].cout;
    out[7 + 3 * i] = g_model.len_out[i];
    out[8 + 3 * i] = g_model.conv[i].cin * g_model.conv[i].k;
  }
  return 0;
}

API int h_configure(const b1_cfg_t* cfg, uint32_t budget, b1_mem_t* mem) {
  if (budget > g_arena_size) {
    free(g_arena);
    g_arena = (uint8_t*)malloc(budget + 16);
    g_arena_size = budget;
  }
  return b1_configure(&g_model, cfg, g_arena, budget, mem);
}

API void h_cfg_default(b1_cfg_t* c) { b1_cfg_default(c); }
API int h_predict(const int8_t* x, float* logits) { return b1_predict(x, logits); }
API int h_predict_batch(const int8_t* x, int n, int* preds) {
  float logits[B1_MAX_OUT];
  const int sz = g_model.C * g_model.T;
  for (int i = 0; i < n; i++) preds[i] = b1_predict(x + (size_t)i * sz, logits);
  return 0;
}
API int h_predict_int8_batch(const int8_t* x, int n, int* preds) {
  float logits[B1_MAX_OUT];
  const int sz = g_model.C * g_model.T;
  for (int i = 0; i < n; i++) preds[i] = b1_predict_int8_baseline(&g_model, x + (size_t)i * sz, logits);
  return 0;
}
API int h_logits_int8(const int8_t* x, float* logits) { return b1_predict_int8_baseline(&g_model, x, logits); }
API int h_add(int cls, const int8_t* x) { return b1_add_example(cls, x); }
API int h_train(int cls, b1_train_stats_t* st) { return b1_train_class(cls, st); }
API int h_count_class(int cls) { return b1_buffer_count_class(cls); }
API void h_get_mem(b1_mem_t* m) { *m = *b1_mem(); }

API void h_preprocess(const float* raw, int n, int8_t* out) {
  float scratch[64 * 16];
  b1_preprocess(&g_model, raw, n, scratch, out);
}
API void h_resample(const float* raw, int n, int ch, float* out, int T) {
  nm_resample_linear(raw, n, ch, out, T);
}
/* engine self-test helpers */
API void h_pack_roundtrip(const int8_t* q, int n, int bits, int8_t* out) {
  uint8_t buf[4096];
  nm_pack_codes(q, n, bits, buf);
  nm_unpack_codes(buf, n, bits, out);
}
