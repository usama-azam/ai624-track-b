/*
 * B2 encoder core: int8 conv layers evaluated ROW-STREAMED with per-layer ring
 * buffers (each layer keeps only k rows of its input), so peak activation memory
 * is ~sum(k_l * W_l * C_l) instead of whole feature maps. Also provides a naive
 * whole-map mode (the "memory wall" baseline), latent -> b-bit codes and
 * channel-major packing. Same file runs on the Nano and in the host DLL.
 */
#ifndef B2_ENC_H
#define B2_ENC_H
#include <stdint.h>
#include <stddef.h>
#include "../nanoml/nm_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

#define B2_MAX_LAYERS 8

/* source row: write input row y (W*3 int8, HWC, value = pixel8 - 128) */
typedef void (*b2_src_fn)(void* ctx, int y, int8_t* out);

typedef struct {
  const nm_qconv2d_t* L; int n;
  int H[B2_MAX_LAYERS + 1], W[B2_MAX_LAYERS + 1];   /* H[l],W[l] = input dims of layer l; [n] = latent */
  int8_t* ring[B2_MAX_LAYERS]; int have[B2_MAX_LAYERS];
  uint32_t ring_bytes;
  b2_src_fn src; void* src_ctx;
  uint32_t (*now_us)(void);
  uint32_t layer_us[B2_MAX_LAYERS];
  int fast;   /* 1 = im2col + SMLAD kernel (default), 0 = reference nm_qconv2d_rows */
  /* optional (2026-12-14): weights pre-expanded to 16-bit pairs in RAM (b2_prepare_weights); a layer with
     wexp[l] != 0 uses the 4-output-channels-per-pass kernel. Same integer sums -> bit-identical results. */
  uint32_t* wexp[B2_MAX_LAYERS];
  /* optional: called after every row the encoder produces (any layer) - the sketch sends BLE packets here */
  void (*row_hook)(void* ctx); void* hook_ctx;
} b2_net_t;

/* geometry for an H0 x W0 input; returns bytes of work memory needed for rings */
uint32_t b2_geometry(b2_net_t* net, const nm_qconv2d_t* layers, int n, int H0, int W0);
/* assign rings inside `work` (>= b2_geometry bytes) */
int b2_bind(b2_net_t* net, uint8_t* work, uint32_t work_size);
/* bytes needed by b2_prepare_weights (0 if no layer qualifies: groups == 1 and k*k*cin % 4 == 0) */
uint32_t b2_wexp_bytes(const b2_net_t* net);
/* expand int8 weights [cout][plen] into words (w0,w2),(w1,w3) per 4 weights; buf 4-byte aligned. 0 = ok */
int b2_prepare_weights(b2_net_t* net, uint32_t* buf, uint32_t bytes);
/* run the encoder; latent: H[n]*W[n]*cout int8 (HWC) */
void b2_encode(b2_net_t* net, b2_src_fn src, void* ctx, int8_t* latent);

/* int8 latent -> b-bit codes (one byte per value, channel-major [N][H*W]).
   lut[q+128] = round(sigmoid(s_out*(q-zp_out)) * (2^bits-1)), built by export_b2.py */
void b2_latent_codes(const int8_t* latent, int HW, int N, const uint8_t* lut, uint8_t* codes);
/* pack the first k channels: each channel is ceil(HW*bits/8) bytes, LSB-first */
int  b2_chan_bytes(int HW, int bits);
int  b2_pack(const uint8_t* codes, int HW, int k, int bits, uint8_t* out);

/* camera RGB565 (big-endian bytes, as read by OV767X) source */
typedef struct { const uint8_t* frame; int W; } b2_rgb565_src_t;
void b2_src_rgb565(void* ctx, int y, int8_t* out);
/* host: RGB888 uint8 HWC source */
typedef struct { const uint8_t* img; int W; } b2_rgb888_src_t;
void b2_src_rgb888(void* ctx, int y, int8_t* out);

#ifdef __cplusplus
}
#endif
#endif
