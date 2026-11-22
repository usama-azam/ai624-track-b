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

API int h_info(int* out) {
  out[0] = B2_N_LAYERS; out[1] = B2_N_CH; out[2] = B2_BITS; out[3] = B2_LAT_H; out[4] = B2_LAT_W;
  out[5] = (int)B2_RING_BYTES; out[6] = B2_OUT_ZP;
  return 0;
}

/* encode an H x W RGB888 image; latent is (H/s)*(W/s)*N int8 (HWC), dims in dims[0..1] */
static int g_fast = 1;
API void h_set_fast(int f) { g_fast = f; }

static int run(int H, int W, b2_src_fn src, void* ctx, int8_t* latent, int* dims) {
  b2_net_t net;
  uint32_t bytes = b2_geometry(&net, B2_LAYERS, B2_N_LAYERS, H, W);
  net.fast = g_fast;
  uint8_t* work = (uint8_t*)malloc(bytes + 16);
  b2_bind(&net, work, bytes);
  b2_encode(&net, src, ctx, latent);
  dims[0] = net.H[B2_N_LAYERS]; dims[1] = net.W[B2_N_LAYERS];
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
  b2_latent_codes(latent, HW, B2_N_CH, B2_CODE_LUT, codes);
}

API int h_pack(const uint8_t* codes, int HW, int k, uint8_t* out) { return b2_pack(codes, HW, k, B2_BITS, out); }
