/* nanoml kernels — see nm_ops.h. Plain C99, no dynamic allocation. */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "nm_ops.h"
#include <math.h>
#include <string.h>

/* ---------------- utilities ---------------- */
int32_t nm_round(float v) { return (int32_t)floorf(v + 0.5f); }
int8_t nm_sat8(int32_t v) { return (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v)); }
float nm_dequant(int8_t q, float s, int32_t zp) { return s * (float)((int32_t)q - zp); }
int8_t nm_quant(float r, float s, int32_t zp) { return nm_sat8(nm_round(r / s) + zp); }

void nm_rng_seed(nm_rng_t* r, uint32_t seed) { r->s = seed ? seed : 0x9E3779B9u; }
uint32_t nm_rng_u32(nm_rng_t* r) {
  uint32_t x = r->s;
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  r->s = x;
  return x;
}
float nm_rng_uniform(nm_rng_t* r) { return (float)(nm_rng_u32(r) >> 8) * (1.0f / 16777216.0f); }
int nm_rng_int(nm_rng_t* r, int n) { return n <= 1 ? 0 : (int)(nm_rng_u32(r) % (uint32_t)n); }
float nm_rng_normal(nm_rng_t* r) {
  /* Irwin–Hall with 4 terms, rescaled to unit variance */
  float s = nm_rng_uniform(r) + nm_rng_uniform(r) + nm_rng_uniform(r) + nm_rng_uniform(r);
  return (s - 2.0f) * 1.7320508f;
}

/* ---------------- int8 1-D ---------------- */
int nm_conv_out_len(int len_in, int k, int stride, int pad) {
  return (len_in + 2 * pad - k) / stride + 1;
}

void nm_qconv1d(const nm_qconv1d_t* L, const int8_t* x, int len_in, int8_t* y) {
  const int lo = nm_conv_out_len(len_in, L->k, L->stride, L->pad);
  const int lo_clamp = L->relu ? L->zp_out : -128;
  for (int co = 0; co < L->cout; co++) {
    const int8_t* wc = L->w_q + (size_t)co * L->cin * L->k;
    const float m = L->mult[co];
    for (int t = 0; t < lo; t++) {
      int32_t acc = L->b_q[co];
      const int t0 = t * L->stride - L->pad;
      for (int ci = 0; ci < L->cin; ci++) {
        const int8_t* xc = x + (size_t)ci * len_in;
        const int8_t* wk = wc + ci * L->k;
        for (int j = 0; j < L->k; j++) {
          const int ti = t0 + j;
          const int32_t xv = (ti < 0 || ti >= len_in) ? L->zp_in : (int32_t)xc[ti];
          acc += (int32_t)wk[j] * xv;
        }
      }
      int32_t q = nm_round((float)acc * m) + L->zp_out;
      if (q < lo_clamp) q = lo_clamp;
      y[(size_t)co * lo + t] = nm_sat8(q);
    }
  }
}

void nm_qgap1d(const int8_t* x, int C, int T, int8_t* y) {
  for (int c = 0; c < C; c++) {
    int32_t s = 0;
    for (int t = 0; t < T; t++) s += x[c * T + t];
    y[c] = nm_sat8(nm_round((float)s / (float)T));
  }
}

/* ---------------- float 1-D ---------------- */
void nm_conv1d_f(const float* x, int cin, int len_in, const float* w, const float* b,
                 int cout, int k, int stride, int pad, float* y) {
  const int lo = nm_conv_out_len(len_in, k, stride, pad);
  for (int co = 0; co < cout; co++) {
    const float* wc = w + (size_t)co * cin * k;
    for (int t = 0; t < lo; t++) {
      float acc = b ? b[co] : 0.0f;
      const int t0 = t * stride - pad;
      for (int ci = 0; ci < cin; ci++) {
        const float* xc = x + (size_t)ci * len_in;
        const float* wk = wc + ci * k;
        for (int j = 0; j < k; j++) {
          const int ti = t0 + j;
          if (ti >= 0 && ti < len_in) acc += wk[j] * xc[ti];
        }
      }
      y[(size_t)co * lo + t] = acc;
    }
  }
}

void nm_conv1d_f_bwd(const float* x, int cin, int len_in, const float* w,
                     int cout, int k, int stride, int pad,
                     const float* dy, float* dw, float* db, float* dx) {
  const int lo = nm_conv_out_len(len_in, k, stride, pad);
  if (dx) memset(dx, 0, sizeof(float) * (size_t)cin * len_in);
  for (int co = 0; co < cout; co++) {
    const float* wc = w + (size_t)co * cin * k;
    float* dwc = dw ? dw + (size_t)co * cin * k : 0;
    const float* dyc = dy + (size_t)co * lo;
    for (int t = 0; t < lo; t++) {
      const float g = dyc[t];
      if (g == 0.0f) continue;
      if (db) db[co] += g;
      const int t0 = t * stride - pad;
      for (int ci = 0; ci < cin; ci++) {
        const float* xc = x + (size_t)ci * len_in;
        for (int j = 0; j < k; j++) {
          const int ti = t0 + j;
          if (ti < 0 || ti >= len_in) continue;
          if (dwc) dwc[ci * k + j] += g * xc[ti];
          if (dx) dx[(size_t)ci * len_in + ti] += g * wc[ci * k + j];
        }
      }
    }
  }
}

void nm_relu_f(float* x, int n) { for (int i = 0; i < n; i++) if (x[i] < 0.0f) x[i] = 0.0f; }
void nm_relu_f_bwd(const float* y, float* dy, int n) { for (int i = 0; i < n; i++) if (y[i] <= 0.0f) dy[i] = 0.0f; }

void nm_gap1d_f(const float* x, int C, int T, float* y) {
  const float inv = 1.0f / (float)T;
  for (int c = 0; c < C; c++) {
    float s = 0.0f;
    for (int t = 0; t < T; t++) s += x[c * T + t];
    y[c] = s * inv;
  }
}
void nm_gap1d_f_bwd(const float* dy, int C, int T, float* dx) {
  const float inv = 1.0f / (float)T;
  for (int c = 0; c < C; c++) for (int t = 0; t < T; t++) dx[c * T + t] = dy[c] * inv;
}

void nm_dense_f(const float* x, int nin, const float* w, const float* b, int nout, float* y) {
  for (int o = 0; o < nout; o++) {
    float acc = b ? b[o] : 0.0f;
    const float* wo = w + (size_t)o * nin;
    for (int i = 0; i < nin; i++) acc += wo[i] * x[i];
    y[o] = acc;
  }
}
void nm_dense_f_bwd(const float* x, int nin, const float* w, int nout,
                    const float* dy, float* dw, float* db, float* dx) {
  if (dx) memset(dx, 0, sizeof(float) * (size_t)nin);
  for (int o = 0; o < nout; o++) {
    const float g = dy[o];
    if (g == 0.0f) continue;
    if (db) db[o] += g;
    const float* wo = w + (size_t)o * nin;
    float* dwo = dw ? dw + (size_t)o * nin : 0;
    for (int i = 0; i < nin; i++) {
      if (dwo) dwo[i] += g * x[i];
      if (dx) dx[i] += g * wo[i];
    }
  }
}

float nm_softmax_ce(const float* logits, const uint8_t* mask, int n, int label, float* dl) {
  float mx = -1e30f;
  for (int j = 0; j < n; j++) if (mask[j] && logits[j] > mx) mx = logits[j];
  float sum = 0.0f;
  for (int j = 0; j < n; j++) {
    if (mask[j]) { dl[j] = expf(logits[j] - mx); sum += dl[j]; }
    else dl[j] = 0.0f;
  }
  const float inv = 1.0f / sum;
  float p_label = 1e-12f;
  for (int j = 0; j < n; j++) {
    if (!mask[j]) continue;
    dl[j] *= inv;
    if (j == label) { p_label = dl[j] > 1e-12f ? dl[j] : 1e-12f; dl[j] -= 1.0f; }
  }
  return -logf(p_label);
}

int nm_argmax_masked(const float* v, const uint8_t* mask, int n) {
  int best = -1; float bv = -1e30f;
  for (int j = 0; j < n; j++) if ((!mask || mask[j]) && v[j] > bv) { bv = v[j]; best = j; }
  return best;
}

void nm_sgd_momentum(float* w, float* g, float* v, int n, float lr, float mu, float wd, float inv_batch) {
  for (int i = 0; i < n; i++) {
    const float gi = g[i] * inv_batch + wd * w[i];
    v[i] = mu * v[i] + gi;
    w[i] -= lr * v[i];
    g[i] = 0.0f;
  }
}

/* ---------------- preprocessing ---------------- */
void nm_resample_linear(const float* x, int n, int ch, float* out, int T) {
  for (int t = 0; t < T; t++) {
    float pos = (T == 1 || n == 1) ? 0.0f : (float)t * (float)(n - 1) / (float)(T - 1);
    int i0 = (int)floorf(pos);
    if (i0 > n - 1) i0 = n - 1;
    int i1 = i0 + 1 < n ? i0 + 1 : n - 1;
    const float a = pos - (float)i0;
    for (int c = 0; c < ch; c++) {
      const float v0 = x[(size_t)i0 * ch + c], v1 = x[(size_t)i1 * ch + c];
      out[(size_t)c * T + t] = v0 + a * (v1 - v0);
    }
  }
}

/* ---------------- packing ---------------- */
int nm_pack_bytes(int n, int bits) { return 2 + (n * bits + 7) / 8; }

void nm_pack_codes(const int8_t* q, int n, int bits, uint8_t* out) {
  if (bits >= 8) { out[0] = 0x80; out[1] = 0x7F; memcpy(out + 2, q, (size_t)n); return; }
  int lo = 127, hi = -128;
  for (int i = 0; i < n; i++) { if (q[i] < lo) lo = q[i]; if (q[i] > hi) hi = q[i]; }
  out[0] = (uint8_t)(int8_t)lo; out[1] = (uint8_t)(int8_t)hi;
  const int levels = (1 << bits) - 1;
  const float range = (float)(hi - lo);
  uint8_t* p = out + 2;
  memset(p, 0, (size_t)((n * bits + 7) / 8));
  for (int i = 0; i < n; i++) {
    int32_t c = range > 0.0f ? nm_round((float)(q[i] - lo) * (float)levels / range) : 0;
    if (c < 0) c = 0; if (c > levels) c = levels;
    const int bitpos = i * bits;
    for (int b = 0; b < bits; b++)
      if (c & (1 << b)) p[(bitpos + b) >> 3] |= (uint8_t)(1u << ((bitpos + b) & 7));
  }
}

void nm_unpack_codes(const uint8_t* in, int n, int bits, int8_t* q) {
  if (bits >= 8) { memcpy(q, in + 2, (size_t)n); return; }
  const int lo = (int8_t)in[0], hi = (int8_t)in[1];
  const int levels = (1 << bits) - 1;
  const float step = (float)(hi - lo) / (float)levels;
  const uint8_t* p = in + 2;
  for (int i = 0; i < n; i++) {
    int c = 0;
    const int bitpos = i * bits;
    for (int b = 0; b < bits; b++)
      if (p[(bitpos + b) >> 3] & (1u << ((bitpos + b) & 7))) c |= 1 << b;
    q[i] = nm_sat8(nm_round((float)lo + step * (float)c));
  }
}

/* ---------------- int8 2-D conv (HWC), row-streamed ---------------- */
void nm_qconv2d_rows(const nm_qconv2d_t* L, nm_row_fn get_row, void* ctx,
                     int H_in, int W_in, int oy0, int oy1, int W_out, int8_t* y) {
  const int k = L->k, cin = L->cin, cout = L->cout;
  const int groups = L->groups > 0 ? L->groups : 1;
  const int cin_g = cin / groups, cout_g = cout / groups;
  const int lo_clamp = L->relu ? L->zp_out : -128;
  const int8_t* rows[16];
  for (int oy = oy0; oy < oy1; oy++) {
    for (int ky = 0; ky < k; ky++) {
      const int iy = oy * L->stride + ky - L->pad;
      rows[ky] = (iy < 0 || iy >= H_in) ? 0 : get_row(ctx, iy);
    }
    int8_t* yrow = y + (size_t)(oy - oy0) * W_out * cout;
    for (int ox = 0; ox < W_out; ox++) {
      const int ix0 = ox * L->stride - L->pad;
      for (int co = 0; co < cout; co++) {
        int32_t acc = L->b_q[co];
        const int ci0 = (co / cout_g) * cin_g;           /* first input channel of this group */
        const int8_t* wc = L->w_q + (size_t)co * k * k * cin_g;
        for (int ky = 0; ky < k; ky++) {
          const int8_t* r = rows[ky];
          const int8_t* wk = wc + ky * k * cin_g;
          for (int kx = 0; kx < k; kx++) {
            const int ix = ix0 + kx;
            const int8_t* wkk = wk + kx * cin_g;
            if (!r || ix < 0 || ix >= W_in) {
              int32_t ws = 0;
              for (int ci = 0; ci < cin_g; ci++) ws += wkk[ci];
              acc += ws * L->zp_in;
            } else {
              const int8_t* px = r + (size_t)ix * cin + ci0;
              for (int ci = 0; ci < cin_g; ci++) acc += (int32_t)wkk[ci] * (int32_t)px[ci];
            }
          }
        }
        int32_t q = nm_round((float)acc * L->mult[co]) + L->zp_out;
        if (q < lo_clamp) q = lo_clamp;
        yrow[(size_t)ox * cout + co] = nm_sat8(q);
      }
    }
  }
}
