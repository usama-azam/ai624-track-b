/* Host build of the firmware encoder (same b2_enc.c / nm_ops.c / encoder_model.h). */
#include <stdlib.h>
#include <string.h>
#include "../../firmware/b2_encoder/src/b2/b2_enc.h"
#include "../../firmware/b2_encoder/src/b2/encoder_model.h"

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

/* second encoder of the same firmware (B2F_ prefix); h_set_model selects it, as ENC does on the board */
#include "../../firmware/b2_encoder/src/b2/encoder_model_fast.h"
typedef struct { const nm_qconv2d_t* L; int n; int ring; int zp; const uint8_t* lut; } h_model_t;
static const h_model_t g_models[2] = { { B2_LAYERS, B2_N_LAYERS, (int)B2_RING_BYTES, B2_OUT_ZP, B2_CODE_LUT },
                                       { B2F_LAYERS, B2F_N_LAYERS, (int)B2F_RING_BYTES, B2F_OUT_ZP, B2F_CODE_LUT } };
static int g_model = 0;
API void h_set_model(int m) { g_model = (m == 1); }

API int h_info(int* out) {
  const h_model_t* M = &g_models[g_model];
  out[0] = M->n; out[1] = B2_N_CH; out[2] = B2_BITS; out[3] = B2_LAT_H; out[4] = B2_LAT_W;
  out[5] = M->ring; out[6] = M->zp; out[7] = g_model;
  return 0;
}

/* encode an H x W RGB888 image; latent is (H/s)*(W/s)*N int8 (HWC), dims in dims[0..1] */
static int g_fast = 1;
API void h_set_fast(int f) { g_fast = f; }
/* 1 = use the expanded-weight kernel (as the board does since 2026-12-14); 0 = im2col kernel. Same results. */
static int g_wexp = 1;
API void h_set_wexp(int f) { g_wexp = f; }

static int run(int H, int W, b2_src_fn src, void* ctx, int8_t* latent, int* dims) {
  b2_net_t net;
  uint32_t bytes = b2_geometry(&net, g_models[g_model].L, g_models[g_model].n, H, W);
  net.fast = g_fast;
  uint8_t* work = (uint8_t*)malloc(bytes + 16);
  b2_bind(&net, work, bytes);
  uint32_t* wexp = 0;
  const uint32_t wb = b2_wexp_bytes(&net);
  if (g_wexp && wb) { wexp = (uint32_t*)malloc(wb); b2_prepare_weights(&net, wexp, wb); }
  b2_encode(&net, src, ctx, latent);
  dims[0] = net.H[net.n]; dims[1] = net.W[net.n];
  free(wexp);
  free(work);
  return (int)bytes;
}

API int h_encode_rgb888(const uint8_t* img, int H, int W, int8_t* latent, int* dims) {
  b2_rgb888_src_t s = { img, W };
  return run(H, W, b2_src_rgb888, &s, latent, dims);
}

API int h_encode_rgb565(const uint8_t* frame, int H, int W, int8_t* latent, int* dims) {
  b2_rgb565_src_t s = { frame, W };
  return run(H, W, b2_src_rgb565, &s, latent, dims);
}

API void h_codes(const int8_t* latent, int HW, uint8_t* codes) {
  b2_latent_codes(latent, HW, B2_N_CH, g_models[g_model].lut, codes);
}

API int h_pack(const uint8_t* codes, int HW, int k, uint8_t* out) { return b2_pack(codes, HW, k, B2_BITS, out); }
