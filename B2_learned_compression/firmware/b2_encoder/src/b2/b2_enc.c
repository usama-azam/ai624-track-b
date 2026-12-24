/*
 * B2 encoder kernels (API in b2_enc.h). The same file runs on the Nano and in the PC library (python/b2c.py).
 * conv_rows() picks one of three kernels per layer:
 *   conv_rows_wexp : ordinary (non-grouped) conv layers when b2_prepare_weights() found RAM for the widened
 *                    weights. Weights are widened once at boot into 16-bit pairs, the patch is padded to a
 *                    multiple of 4 (first layer 5x5x3 = 75 -> 76, zero weight), and each widened patch word
 *                    feeds four output channels through SMLAD. The inner loop never reads flash.
 *   conv_rows_fast : im2col + SMLAD on the int8 weights in flash; used for grouped / depthwise layers and when
 *                    there are no widened weights.
 *   nm_qconv2d_rows: the plain reference kernel from common/nanoml (fallback; also the bit-exactness reference).
 * b2_encode() pulls rows through the per-layer ring buffers, so only k rows of each feature map exist at a time.
 * Off the Cortex-M4 the SMLAD / SXTB16 helpers are plain C with identical results, and both builds use
 * fp-contract=off, so board and PC produce bit-identical latent codes. This file is compiled at O3 (the core
 * default is -Os); speeds and the kernel history are in README_B2.md.
 */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("O3", "fp-contract=off")
#endif
#include "b2_enc.h"
#include <string.h>
#include <math.h>

/* ------------------------------------------------------------------ */
/* fast kernel: per output pixel, gather the k*k*cin_g input patch once  */
/* (im2col, padding filled with zp_in), then one dot product per output  */
/* channel. On Cortex-M4 the dot uses SMLAD (2 int8 MACs/instruction).   */
/* Integer arithmetic only -> bit-identical to the reference kernel.     */
/* ------------------------------------------------------------------ */
#define B2_PATCH_MAX 1024
static int8_t g_patch[B2_PATCH_MAX] __attribute__((aligned(4)));

#if defined(__ARM_ARCH_7EM__)
static inline int32_t smlad_(int32_t a, int32_t b, int32_t acc) { int32_t r; __asm__("smlad %0,%1,%2,%3" : "=r"(r) : "r"(a), "r"(b), "r"(acc)); return r; }
static inline int32_t sxtb16_(int32_t a) { int32_t r; __asm__("sxtb16 %0,%1" : "=r"(r) : "r"(a)); return r; }
static inline int32_t sxtb16r8_(int32_t a) { int32_t r; __asm__("sxtb16 %0,%1,ror #8" : "=r"(r) : "r"(a)); return r; }
#else
/* portable equivalents (host DLL): same results as the Cortex-M4 instructions */
static inline int32_t sxtb16_(int32_t a) {
  const uint32_t u = (uint32_t)a;
  const uint32_t lo = (uint32_t)(uint16_t)(int16_t)(int8_t)(u & 0xFF), hi = (uint32_t)(uint16_t)(int16_t)(int8_t)((u >> 16) & 0xFF);
  return (int32_t)(lo | (hi << 16));
}
static inline int32_t sxtb16r8_(int32_t a) { const uint32_t u = (uint32_t)a; return sxtb16_((int32_t)((u >> 8) | (u << 24))); }
static inline int32_t smlad_(int32_t a, int32_t b, int32_t acc) {
  return acc + (int32_t)(int16_t)((uint32_t)a & 0xFFFF) * (int32_t)(int16_t)((uint32_t)b & 0xFFFF)
             + (int32_t)(int16_t)((uint32_t)a >> 16) * (int32_t)(int16_t)((uint32_t)b >> 16);
}
#endif

/* ------------------------------------------------------------------ */
/* expanded-weight kernel (2026-12-14): weights are expanded ONCE (boot) */
/* into 16-bit pairs in RAM, the patch once per output pixel, and each  */
/* expanded patch word is reused for 4 output channels: per 8 MACs one  */
/* patch load + 4 weight loads + 4 SMLAD, and no flash reads in the     */
/* inner loop. Integer sums are the same -> bit-identical latents.      */
/* ------------------------------------------------------------------ */
static uint32_t g_pexp[B2_PATCH_MAX / 2];

static int wexp_ok(const nm_qconv2d_t* L) {
  const int groups = L->groups > 0 ? L->groups : 1;
  const int plen4 = (L->k * L->k * L->cin + 3) & ~3;   /* patch padded to a multiple of 4 (e.g. 5x5x3 = 75 -> 76) */
  return groups == 1 && plen4 <= B2_PATCH_MAX;
}

uint32_t b2_wexp_bytes(const b2_net_t* net) {
  uint32_t b = 0;
  for (int l = 0; l < net->n; l++)
    if (wexp_ok(&net->L[l])) b += (uint32_t)net->L[l].cout * (uint32_t)((net->L[l].k * net->L[l].k * net->L[l].cin + 3) & ~3) * 2u;
  return b;
}

int b2_prepare_weights(b2_net_t* net, uint32_t* buf, uint32_t bytes) {
  if (bytes < b2_wexp_bytes(net)) return -1;
  for (int l = 0; l < net->n; l++) {
    const nm_qconv2d_t* L = &net->L[l];
    net->wexp[l] = 0;
    if (!wexp_ok(L)) continue;
    const int plen = L->k * L->k * L->cin;
    net->wexp[l] = buf;
    for (int co = 0; co < L->cout; co++) {
      const int8_t* w = L->w_q + (size_t)co * plen;
      for (int i = 0; i < plen; i += 4) {
        int8_t w4[4] = { 0, 0, 0, 0 };              /* padding weights are 0: the extra products add nothing */
        memcpy(w4, w + i, (size_t)(plen - i < 4 ? plen - i : 4));
        int32_t wv; memcpy(&wv, w4, 4);
        *buf++ = (uint32_t)sxtb16_(wv);     /* (w0, w2) */
        *buf++ = (uint32_t)sxtb16r8_(wv);   /* (w1, w3) */
      }
    }
  }
  return 0;
}

static void conv_rows_wexp(const nm_qconv2d_t* L, const uint32_t* wexp, nm_row_fn get_row, void* ctx, int H_in,
                           int W_in, int oy, int W_out, int8_t* y) {
  const int k = L->k, cin = L->cin, cout = L->cout;
  const int plen = k * k * cin, plen4 = (plen + 3) & ~3, nw = plen4 / 2;
  const int lo_clamp = L->relu ? L->zp_out : -128;
  memset(g_patch + plen, 0, (size_t)(plen4 - plen));   /* pad bytes meet zero weights */
  const int8_t* rows[16];
  for (int ky = 0; ky < k; ky++) {
    const int iy = oy * L->stride + ky - L->pad;
    rows[ky] = (iy < 0 || iy >= H_in) ? 0 : get_row(ctx, iy);
  }
  for (int ox = 0; ox < W_out; ox++) {
    const int ix0 = ox * L->stride - L->pad;
    int8_t* p = g_patch;
    for (int ky = 0; ky < k; ky++) {
      const int8_t* r = rows[ky];
      for (int kx = 0; kx < k; kx++) {
        const int ix = ix0 + kx;
        if (!r || ix < 0 || ix >= W_in) memset(p, (int8_t)L->zp_in, (size_t)cin);
        else memcpy(p, r + (size_t)ix * cin, (size_t)cin);
        p += cin;
      }
    }
    for (int i = 0, j = 0; i < plen4; i += 4, j += 2) {
      int32_t av; memcpy(&av, g_patch + i, 4);
      g_pexp[j] = (uint32_t)sxtb16_(av); g_pexp[j + 1] = (uint32_t)sxtb16r8_(av);
    }
    int co = 0;
    for (; co + 4 <= cout; co += 4) {
      const uint32_t* w0 = wexp + (size_t)co * nw;
      const uint32_t* w1 = w0 + nw; const uint32_t* w2 = w1 + nw; const uint32_t* w3 = w2 + nw;
      int32_t a0 = L->b_q[co], a1 = L->b_q[co + 1], a2 = L->b_q[co + 2], a3 = L->b_q[co + 3];
      for (int j = 0; j < nw; j++) {
        const int32_t pv = (int32_t)g_pexp[j];
        a0 = smlad_(pv, (int32_t)w0[j], a0); a1 = smlad_(pv, (int32_t)w1[j], a1);
        a2 = smlad_(pv, (int32_t)w2[j], a2); a3 = smlad_(pv, (int32_t)w3[j], a3);
      }
      const int32_t acc[4] = { a0, a1, a2, a3 };
      for (int t = 0; t < 4; t++) {
        int32_t q = nm_round((float)acc[t] * L->mult[co + t]) + L->zp_out;
        if (q < lo_clamp) q = lo_clamp;
        y[(size_t)ox * cout + co + t] = nm_sat8(q);
      }
    }
    for (; co < cout; co++) {
      const uint32_t* w0 = wexp + (size_t)co * nw;
      int32_t a0 = L->b_q[co];
      for (int j = 0; j < nw; j++) a0 = smlad_((int32_t)g_pexp[j], (int32_t)w0[j], a0);
      int32_t q = nm_round((float)a0 * L->mult[co]) + L->zp_out;
      if (q < lo_clamp) q = lo_clamp;
      y[(size_t)ox * cout + co] = nm_sat8(q);
    }
  }
}

static inline int32_t dot_i8(const int8_t* a, const int8_t* w, int n, int32_t acc) {
  int i = 0;
#if defined(__ARM_ARCH_7EM__)
  for (; i + 4 <= n; i += 4) {
    int32_t av, wv;
    __builtin_memcpy(&av, a + i, 4); __builtin_memcpy(&wv, w + i, 4);   /* single unaligned LDR on M4 */
    acc = smlad_(sxtb16_(av), sxtb16_(wv), acc);
    acc = smlad_(sxtb16r8_(av), sxtb16r8_(wv), acc);
  }
#endif
  for (; i < n; i++) acc += (int32_t)a[i] * (int32_t)w[i];
  return acc;
}

static void conv_rows_fast(const nm_qconv2d_t* L, nm_row_fn get_row, void* ctx, int H_in, int W_in,
                           int oy, int W_out, int8_t* y) {
  const int k = L->k, cin = L->cin, cout = L->cout;
  const int groups = L->groups > 0 ? L->groups : 1;
  const int cin_g = cin / groups, cout_g = cout / groups;
  const int plen = k * k * cin_g;
  const int lo_clamp = L->relu ? L->zp_out : -128;
  const int8_t* rows[16];
  for (int ky = 0; ky < k; ky++) {
    const int iy = oy * L->stride + ky - L->pad;
    rows[ky] = (iy < 0 || iy >= H_in) ? 0 : get_row(ctx, iy);
  }
  for (int ox = 0; ox < W_out; ox++) {
    const int ix0 = ox * L->stride - L->pad;
    for (int g = 0; g < groups; g++) {
      int8_t* p = g_patch;
      for (int ky = 0; ky < k; ky++) {
        const int8_t* r = rows[ky];
        for (int kx = 0; kx < k; kx++) {
          const int ix = ix0 + kx;
          if (!r || ix < 0 || ix >= W_in) { for (int c = 0; c < cin_g; c++) p[c] = (int8_t)L->zp_in; }
          else { const int8_t* src = r + (size_t)ix * cin + g * cin_g; for (int c = 0; c < cin_g; c++) p[c] = src[c]; }
          p += cin_g;
        }
      }
      for (int cg = 0; cg < cout_g; cg++) {
        const int co = g * cout_g + cg;
        const int32_t acc = dot_i8(g_patch, L->w_q + (size_t)co * plen, plen, L->b_q[co]);
        int32_t q = nm_round((float)acc * L->mult[co]) + L->zp_out;
        if (q < lo_clamp) q = lo_clamp;
        y[(size_t)ox * cout + co] = nm_sat8(q);
      }
    }
  }
}

static void conv_rows(b2_net_t* net, const nm_qconv2d_t* L, nm_row_fn get_row, void* ctx, int H_in, int W_in,
                      int oy, int W_out, int8_t* y) {
  const uint32_t* wexp = net->wexp[L - net->L];
  if (net->fast && wexp && L->k <= 16)
    conv_rows_wexp(L, wexp, get_row, ctx, H_in, W_in, oy, W_out, y);
  else if (net->fast && L->k <= 16 && L->k * L->k * (L->cin / (L->groups > 0 ? L->groups : 1)) <= B2_PATCH_MAX)
    conv_rows_fast(L, get_row, ctx, H_in, W_in, oy, W_out, y);
  else
    nm_qconv2d_rows(L, get_row, ctx, H_in, W_in, oy, oy + 1, W_out, y);
}

uint32_t b2_geometry(b2_net_t* net, const nm_qconv2d_t* layers, int n, int H0, int W0) {
  memset(net, 0, sizeof(*net));
  net->fast = 1;
  net->L = layers; net->n = n;
  net->H[0] = H0; net->W[0] = W0;
  uint32_t bytes = 0;
  for (int l = 0; l < n; l++) {
    const nm_qconv2d_t* c = &layers[l];
    net->H[l + 1] = (net->H[l] + 2 * c->pad - c->k) / c->stride + 1;
    net->W[l + 1] = (net->W[l] + 2 * c->pad - c->k) / c->stride + 1;
    bytes += (uint32_t)(c->k * net->W[l] * c->cin);
    bytes = (bytes + 3u) & ~3u;
  }
  net->ring_bytes = bytes;
  return bytes;
}

int b2_bind(b2_net_t* net, uint8_t* work, uint32_t work_size) {
  if (work_size < net->ring_bytes) return -1;
  uint32_t off = 0;
  for (int l = 0; l < net->n; l++) {
    const nm_qconv2d_t* c = &net->L[l];
    net->ring[l] = (int8_t*)(work + off);
    off += (uint32_t)(c->k * net->W[l] * c->cin);
    off = (off + 3u) & ~3u;
  }
  return 0;
}

typedef struct { b2_net_t* net; int l; } row_ctx_t;
static const int8_t* get_row(void* vctx, int iy);

static int8_t* ring_slot(b2_net_t* net, int l, int y) {
  const nm_qconv2d_t* c = &net->L[l];
  return net->ring[l] + (size_t)(y % c->k) * net->W[l] * c->cin;
}

/* make input row iy of layer l available in its ring, computing producers as needed */
static const int8_t* get_row(void* vctx, int iy) {
  row_ctx_t* rc = (row_ctx_t*)vctx;
  b2_net_t* net = rc->net;
  const int l = rc->l;
  while (net->have[l] < iy) {
    const int y = net->have[l] + 1;
    int8_t* dst = ring_slot(net, l, y);
    if (l == 0) {
      net->src(net->src_ctx, y, dst);
    } else {
      row_ctx_t prev = { net, l - 1 };
      const uint32_t t0 = net->now_us ? net->now_us() : 0;
      conv_rows(net, &net->L[l - 1], get_row, &prev, net->H[l - 1], net->W[l - 1], y, net->W[l], dst);
      if (net->now_us) net->layer_us[l - 1] += net->now_us() - t0;
    }
    net->have[l] = y;
    if (net->row_hook) net->row_hook(net->hook_ctx);
  }
  return ring_slot(net, l, iy);
}

void b2_encode(b2_net_t* net, b2_src_fn src, void* ctx, int8_t* latent) {
  net->src = src; net->src_ctx = ctx;
  for (int l = 0; l < net->n; l++) { net->have[l] = -1; net->layer_us[l] = 0; }
  const int last = net->n - 1;
  row_ctx_t rc = { net, last };
  const int rowsz = net->W[net->n] * net->L[last].cout;
  for (int oy = 0; oy < net->H[net->n]; oy++) {
    const uint32_t t0 = net->now_us ? net->now_us() : 0;
    conv_rows(net, &net->L[last], get_row, &rc, net->H[last], net->W[last], oy, net->W[net->n],
              latent + (size_t)oy * rowsz);
    if (net->now_us) net->layer_us[last] += net->now_us() - t0;
    if (net->row_hook) net->row_hook(net->hook_ctx);
  }
  /* layer_us of the producers was measured nested inside the consumer's time:
     subtract to report exclusive per-layer times */
  for (int l = net->n - 1; l > 0; l--) net->layer_us[l] -= net->layer_us[l - 1] < net->layer_us[l] ? net->layer_us[l - 1] : net->layer_us[l];
}

void b2_latent_codes(const int8_t* latent, int HW, int N, const uint8_t* lut, uint8_t* codes) {
  for (int p = 0; p < HW; p++)
    for (int c = 0; c < N; c++)
      codes[(size_t)c * HW + p] = lut[(int)latent[p * N + c] + 128];
}

int b2_chan_bytes(int HW, int bits) { return (HW * bits + 7) / 8; }

int b2_pack(const uint8_t* codes, int HW, int k, int bits, uint8_t* out) {
  const int cb = b2_chan_bytes(HW, bits);
  memset(out, 0, (size_t)cb * k);
  for (int c = 0; c < k; c++) {
    uint8_t* o = out + (size_t)c * cb;
    const uint8_t* q = codes + (size_t)c * HW;
    for (int i = 0; i < HW; i++) {
      const int bp = i * bits;
      const uint32_t v = q[i];
      for (int b = 0; b < bits; b++) if (v & (1u << b)) o[(bp + b) >> 3] |= (uint8_t)(1u << ((bp + b) & 7));
    }
  }
  return cb * k;
}

void b2_src_rgb565(void* vctx, int y, int8_t* out) {
  const b2_rgb565_src_t* s = (const b2_rgb565_src_t*)vctx;
  const uint8_t* row = s->frame + (size_t)y * s->W * 2;
  for (int x = 0; x < s->W; x++) {
    const uint8_t b0 = row[2 * x], b1 = row[2 * x + 1];
    const int r5 = b0 >> 3, g6 = ((b0 & 7) << 3) | (b1 >> 5), b5 = b1 & 0x1f;
    out[3 * x + 0] = (int8_t)(((r5 << 3) | (r5 >> 2)) - 128);
    out[3 * x + 1] = (int8_t)(((g6 << 2) | (g6 >> 4)) - 128);
    out[3 * x + 2] = (int8_t)(((b5 << 3) | (b5 >> 2)) - 128);
  }
}

void b2_src_rgb888(void* vctx, int y, int8_t* out) {
  const b2_rgb888_src_t* s = (const b2_rgb888_src_t*)vctx;
  const uint8_t* row = s->img + (size_t)y * s->W * 3;
  for (int i = 0; i < s->W * 3; i++) out[i] = (int8_t)((int)row[i] - 128);
}
