/*
 * nanoml — tiny int8 inference + float32 training kernels shared by
 * B1 (gesture continual learning) and B2 (camera encoder).
 *
 * The SAME source files are compiled
 *   - into the Arduino sketches (arm-none-eabi-gcc, Cortex-M4F), and
 *   - into a host DLL (zig cc / clang) that Python drives through ctypes,
 * so host sweeps run the identical arithmetic as the board.
 *
 * Conventions
 *   - 1-D tensors are channel-major: x[c][t]  (index c*T + t)
 *   - 2-D tensors (B2) are HWC: x[y][x][c]
 *   - int8 activations are asymmetric per-tensor: real = s * (q - zp)
 *   - int8 weights are symmetric per-output-channel: real = s_w[co] * q
 *   - requantisation uses a float multiplier m = s_in*s_w/s_out and
 *     round-half-up via nm_round(); fp-contraction is disabled in the .c
 *     files so host and device round identically.
 */
#ifndef NM_OPS_H
#define NM_OPS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------- utilities ---------------- */
int32_t nm_round(float v);              /* floor(v + 0.5) */
int8_t  nm_sat8(int32_t v);
float   nm_dequant(int8_t q, float s, int32_t zp);
int8_t  nm_quant(float r, float s, int32_t zp);

/* xorshift32 RNG: deterministic, identical on host and device */
typedef struct { uint32_t s; } nm_rng_t;
void     nm_rng_seed(nm_rng_t* r, uint32_t seed);
uint32_t nm_rng_u32(nm_rng_t* r);
float    nm_rng_uniform(nm_rng_t* r);            /* [0,1) */
int      nm_rng_int(nm_rng_t* r, int n);         /* [0,n) */
float    nm_rng_normal(nm_rng_t* r);             /* approx N(0,1), sum of 4 uniforms */

/* ---------------- int8 1-D layers (B1) ---------------- */
typedef struct {
  int cin, cout, k, stride, pad;
  int relu;                 /* 1 if a ReLU follows (folded into clamp) */
  int32_t zp_in, zp_out;
  float s_in, s_out;
  const int8_t*  w_q;       /* [cout][cin][k] */
  const int32_t* b_q;       /* [cout] bias in accumulator units, zp_in folded */
  const float*   s_w;       /* [cout] per-channel weight scale */
  const float*   mult;      /* [cout] s_in*s_w/s_out */
  const float*   b_f;       /* [cout] float bias (real units) */
} nm_qconv1d_t;

int  nm_conv_out_len(int len_in, int k, int stride, int pad);
void nm_qconv1d(const nm_qconv1d_t* L, const int8_t* x, int len_in, int8_t* y);
/* global average pool on int8 codes; output keeps the input scale/zp */
void nm_qgap1d(const int8_t* x, int C, int T, int8_t* y);

/* ---------------- float 1-D layers (training) ---------------- */
void nm_conv1d_f(const float* x, int cin, int len_in, const float* w, const float* b,
                 int cout, int k, int stride, int pad, float* y);
/* dy: [cout][len_out]; accumulates into dw, db; writes dx (may be NULL) */
void nm_conv1d_f_bwd(const float* x, int cin, int len_in, const float* w,
                     int cout, int k, int stride, int pad,
                     const float* dy, float* dw, float* db, float* dx);
void nm_relu_f(float* x, int n);
void nm_relu_f_bwd(const float* y, float* dy, int n);   /* dy *= (y>0) */
void nm_gap1d_f(const float* x, int C, int T, float* y);
void nm_gap1d_f_bwd(const float* dy, int C, int T, float* dx);
void nm_dense_f(const float* x, int nin, const float* w, const float* b, int nout, float* y);
void nm_dense_f_bwd(const float* x, int nin, const float* w, int nout,
                    const float* dy, float* dw, float* db, float* dx);
/* masked softmax cross-entropy: classes with mask[j]==0 are excluded.
   writes dlogits (prob - onehot) and returns loss */
float nm_softmax_ce(const float* logits, const uint8_t* mask, int n, int label, float* dlogits);
int   nm_argmax_masked(const float* v, const uint8_t* mask, int n);
/* SGD with momentum: v = mu*v + g ; w -= lr*(v + wd*w); g cleared */
void  nm_sgd_momentum(float* w, float* g, float* v, int n, float lr, float mu, float wd, float inv_batch);

/* ---------------- preprocessing (B1) ---------------- */
/* linear resampling of a row-major [n][ch] sequence to channel-major [ch][T] */
void nm_resample_linear(const float* x, int n, int ch, float* out, int T);

/* ---------------- sub-byte packing (replay quantisation) ---------------- */
/* Affine per-sample requantisation of int8 codes to `bits` (1..8) bits.
   header: lo, hi (int8)   payload: ceil(n*bits/8) bytes                    */
int  nm_pack_bytes(int n, int bits);                  /* total bytes incl. 2-byte header */
void nm_pack_codes(const int8_t* q, int n, int bits, uint8_t* out);
void nm_unpack_codes(const uint8_t* in, int n, int bits, int8_t* q);

/* ---------------- int8 2-D conv, HWC (B2 encoder) ---------------- */
typedef struct {
  int cin, cout, k, stride, pad, relu;
  int32_t zp_in, zp_out;
  const int8_t*  w_q;       /* [cout][k][k][cin/groups] */
  const int32_t* b_q;       /* [cout] */
  const float*   mult;      /* [cout] */
  int groups;               /* 1 = dense conv, cin = depthwise */
} nm_qconv2d_t;

/* Computes output rows [oy0, oy1) of a conv whose input rows are provided
   by a row accessor. `get_row(ctx, iy)` returns a pointer to input row iy
   (W_in*cin int8, HWC) or NULL for padding rows. This lets the encoder run
   with line buffers instead of whole feature maps.                        */
typedef const int8_t* (*nm_row_fn)(void* ctx, int iy);
void nm_qconv2d_rows(const nm_qconv2d_t* L, nm_row_fn get_row, void* ctx,
                     int H_in, int W_in, int oy0, int oy1, int W_out, int8_t* y /* rows oy0..oy1-1 */);

#ifdef __cplusplus
}
#endif
#endif
