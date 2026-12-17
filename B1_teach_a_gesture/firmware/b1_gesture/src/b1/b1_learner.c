/* B1 continual learner — see b1_learner.h */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "b1_learner.h"
#include <string.h>
#include <math.h>

#define MAGIC_HEAD 0x4D4E3142u /* 'B1NM' */
#define MAGIC_TAIL 0x444E4531u /* '1END' */

static uint32_t (*g_now)(void) = 0;
void b1_set_clock(uint32_t (*now_us)(void)) { g_now = now_us; }
static uint32_t now_us(void) { return g_now ? g_now() : 0; }

/* ------------------------------------------------------------------ */
/* blob parsing                                                         */
/* ------------------------------------------------------------------ */
typedef struct { const uint8_t* p; const uint8_t* end; int err; } rd_t;
static const void* rd_take(rd_t* r, size_t n) {
  size_t padded = (n + 3u) & ~3u;
  if (r->err || r->p + padded > r->end) { r->err = 1; return 0; }
  const void* q = r->p; r->p += padded; return q;
}
static uint32_t rd_u32(rd_t* r) { const uint32_t* q = (const uint32_t*)rd_take(r, 4); return q ? *q : 0; }
static int32_t rd_i32(rd_t* r) { const int32_t* q = (const int32_t*)rd_take(r, 4); return q ? *q : 0; }
static float rd_f32(rd_t* r) { const float* q = (const float*)rd_take(r, 4); return q ? *q : 0.0f; }

int b1_model_parse(b1_model_t* m, const uint8_t* blob, size_t len) {
  rd_t r = { blob, blob + len, 0 };
  memset(m, 0, sizeof(*m));
  if (((uintptr_t)blob & 3u) != 0) return -10;
  if (rd_u32(&r) != MAGIC_HEAD) return -1;
  const uint32_t ver = rd_u32(&r);
  if (ver != 1 && ver != 2) return -2;
  m->n_conv = (int)rd_u32(&r);
  m->T = (int)rd_u32(&r); m->C = (int)rd_u32(&r);
  m->n_out = (int)rd_u32(&r); m->n_base = (int)rd_u32(&r);
  if (m->n_conv < 1 || m->n_conv > B1_MAX_CONV || m->n_out > B1_MAX_OUT) return -3;
  m->in_scale = rd_f32(&r); m->in_zp = rd_i32(&r);
  m->norm_mean = (const float*)rd_take(&r, 4u * m->C);
  m->norm_std = (const float*)rd_take(&r, 4u * m->C);
  m->amp_target = m->amp_gmax = m->amp_acc_ref = m->amp_gyro_ref = 0.0f;
  if (ver == 2) {   /* intensity normalisation (week 3); version 1 blobs keep the old preprocessing bit for bit */
    m->amp_target = rd_f32(&r); m->amp_gmax = rd_f32(&r);
    m->amp_acc_ref = rd_f32(&r); m->amp_gyro_ref = rd_f32(&r);
  }
  int len_in = m->T;
  for (int i = 0; i < m->n_conv; i++) {
    nm_qconv1d_t* L = &m->conv[i];
    L->cin = (int)rd_u32(&r); L->cout = (int)rd_u32(&r); L->k = (int)rd_u32(&r);
    L->stride = (int)rd_u32(&r); L->pad = (int)rd_u32(&r); L->relu = (int)rd_u32(&r);
    L->zp_in = rd_i32(&r); L->zp_out = rd_i32(&r);
    L->s_in = rd_f32(&r); L->s_out = rd_f32(&r);
    L->w_q = (const int8_t*)rd_take(&r, (size_t)L->cout * L->cin * L->k);
    L->b_q = (const int32_t*)rd_take(&r, 4u * L->cout);
    L->s_w = (const float*)rd_take(&r, 4u * L->cout);
    L->mult = (const float*)rd_take(&r, 4u * L->cout);
    L->b_f = (const float*)rd_take(&r, 4u * L->cout);
    m->len_in[i] = len_in;
    m->len_out[i] = nm_conv_out_len(len_in, L->k, L->stride, L->pad);
    len_in = m->len_out[i];
  }
  m->d_in = (int)rd_u32(&r); m->d_out = (int)rd_u32(&r);
  m->d_zp_in = rd_i32(&r); m->d_s_in = rd_f32(&r);
  m->d_wq = (const int8_t*)rd_take(&r, (size_t)m->d_out * m->d_in);
  m->d_sw = (const float*)rd_take(&r, 4u * m->d_out);
  m->d_bf = (const float*)rd_take(&r, 4u * m->d_out);
  m->names = (const char*)rd_take(&r, (size_t)m->n_out * B1_NAME_LEN);
  m->n_pool = (int)rd_u32(&r);
  m->pool_labels = (const uint8_t*)rd_take(&r, (size_t)m->n_pool);
  m->pool_data = (const int8_t*)rd_take(&r, (size_t)m->n_pool * m->C * m->T);
  if (rd_u32(&r) != MAGIC_TAIL) return -4;
  if (r.err) return -5;
  if (m->d_in != m->conv[m->n_conv - 1].cout || m->d_out != m->n_out) return -6;
  return 0;
}

void b1_cfg_default(b1_cfg_t* c) {
  memset(c, 0, sizeof(*c));
  c->split = 5; c->bits = 8; c->policy = 2; c->evict = 1;
  c->steps = 60; c->b_new = 4; c->b_rep = 12; c->aug = 1; c->imprint = 1;
  c->lr = 0.001f; c->momentum = 0.9f; c->wd = 0.0f; c->seed = 1234u; c->cap_limit = 0;
  c->imprint_margin = 0.0f;
}

/* ------------------------------------------------------------------ */
/* learner state                                                        */
/* ------------------------------------------------------------------ */
typedef struct {
  const b1_model_t* m;
  b1_cfg_t cfg;
  b1_mem_t mem;
  nm_rng_t rng;
  uint8_t known[B1_MAX_OUT];
  int first_tr;                 /* index of first trainable conv (== split) */
  int n_tr_conv;                /* trainable conv layers */
  /* latent description */
  int lat_C, lat_T, lat_n; float lat_s; int32_t lat_zp;
  /* trainable params (float, in arena) */
  float* cw[B1_MAX_CONV]; float* cb[B1_MAX_CONV];
  float* cgw[B1_MAX_CONV]; float* cgb[B1_MAX_CONV];
  float* cvw[B1_MAX_CONV]; float* cvb[B1_MAX_CONV];
  float *dw, *db, *dgw, *dgb, *dvw, *dvb;
  /* activations */
  float* act[B1_MAX_CONV + 1];   /* act[0] = latent (float), act[j+1] = output of trainable conv j */
  float *gap, *logits, *dlogits, *dgap, *scr0, *scr1;
  /* new examples */
  int8_t* new_raw; int n_new; int new_cls;
  /* replay buffer */
  uint8_t* buf; uint8_t* buf_lab; int cap, count;
  int entry_bytes;              /* without label */
} b1_state_t;

static b1_state_t S;
/* int8 ping-pong scratch for the frozen prefix (inference memory, not budget) */
#define B1_I8_SCRATCH 2048
static int8_t g_i8a[B1_I8_SCRATCH], g_i8b[B1_I8_SCRATCH];

const uint8_t* b1_known_mask(void) { return S.known; }
const b1_mem_t* b1_mem(void) { return &S.mem; }
const b1_cfg_t* b1_cfg(void) { return &S.cfg; }

/* bump allocator */
typedef struct { uint8_t* base; uint32_t size, off; int fail; } bump_t;
static void* bump(bump_t* b, uint32_t n) {
  uint32_t off = (b->off + 3u) & ~3u;
  if (off + n > b->size) { b->fail = 1; b->off = off + n; return 0; }
  b->off = off + n;
  return b->base + off;
}

/* ------------------------------------------------------------------ */
/* frozen prefix: int8 input -> int8 latent codes (returns pointer)     */
/* ------------------------------------------------------------------ */
static const int8_t* run_prefix(const b1_model_t* m, const int8_t* x, int split) {
  const int8_t* cur = x;
  int8_t* bufs[2] = { g_i8a, g_i8b };
  int which = 0;
  const int nc = split > m->n_conv ? m->n_conv : split;
  for (int i = 0; i < nc; i++) {
    nm_qconv1d(&m->conv[i], cur, m->len_in[i], bufs[which]);
    cur = bufs[which]; which ^= 1;
  }
  if (split == m->n_conv + 1) {
    const nm_qconv1d_t* L = &m->conv[m->n_conv - 1];
    nm_qgap1d(cur, L->cout, m->len_out[m->n_conv - 1], bufs[which]);
    cur = bufs[which];
  }
  return cur;
}

int b1_predict_int8_baseline(const b1_model_t* m, const int8_t* x, float* logits) {
  const int8_t* g = run_prefix(m, x, m->n_conv + 1);
  for (int o = 0; o < m->d_out; o++) {
    int32_t acc = 0;
    const int8_t* w = m->d_wq + (size_t)o * m->d_in;
    for (int i = 0; i < m->d_in; i++) acc += (int32_t)w[i] * ((int32_t)g[i] - m->d_zp_in);
    logits[o] = (float)acc * m->d_s_in * m->d_sw[o] + m->d_bf[o];
  }
  uint8_t mask[B1_MAX_OUT];
  for (int j = 0; j < m->n_out; j++) mask[j] = (uint8_t)(j < m->n_base);
  return nm_argmax_masked(logits, mask, m->n_out);
}

/* ------------------------------------------------------------------ */
/* trainable suffix                                                     */
/* ------------------------------------------------------------------ */
static void latent_to_float(const int8_t* q, float* out) {
  for (int i = 0; i < S.lat_n; i++) out[i] = S.lat_s * (float)((int32_t)q[i] - S.lat_zp);
}

static void forward_suffix(void) {
  const b1_model_t* m = S.m;
  const float* h = S.act[0];
  int len = S.lat_T;
  for (int j = 0; j < S.n_tr_conv; j++) {
    const int li = S.first_tr + j;
    const nm_qconv1d_t* L = &m->conv[li];
    nm_conv1d_f(h, L->cin, len, S.cw[li], S.cb[li], L->cout, L->k, L->stride, L->pad, S.act[j + 1]);
    len = m->len_out[li];
    nm_relu_f(S.act[j + 1], L->cout * len);
    h = S.act[j + 1];
  }
  if (S.n_tr_conv > 0 || S.first_tr <= m->n_conv) {
    const int Cl = m->conv[m->n_conv - 1].cout;
    nm_gap1d_f(h, Cl, m->len_out[m->n_conv - 1], S.gap);
  } else {
    memcpy(S.gap, h, sizeof(float) * (size_t)m->d_in);
  }
  nm_dense_f(S.gap, m->d_in, S.dw, S.db, m->d_out, S.logits);
}

static float backward_suffix(int label) {
  const b1_model_t* m = S.m;
  const float loss = nm_softmax_ce(S.logits, S.known, m->n_out, label, S.dlogits);
  nm_dense_f_bwd(S.gap, m->d_in, S.dw, m->d_out, S.dlogits, S.dgw, S.dgb, S.n_tr_conv ? S.dgap : 0);
  if (S.n_tr_conv == 0) return loss;
  const int last = m->n_conv - 1;
  float* d = S.scr0; float* dn = S.scr1;
  nm_gap1d_f_bwd(S.dgap, m->conv[last].cout, m->len_out[last], d);
  for (int j = S.n_tr_conv - 1; j >= 0; j--) {
    const int li = S.first_tr + j;
    const nm_qconv1d_t* L = &m->conv[li];
    nm_relu_f_bwd(S.act[j + 1], d, L->cout * m->len_out[li]);
    const int len_in = (j == 0) ? S.lat_T : m->len_out[li - 1];
    nm_conv1d_f_bwd(S.act[j], L->cin, len_in, S.cw[li], L->cout, L->k, L->stride, L->pad,
                    d, S.cgw[li], S.cgb[li], j > 0 ? dn : 0);
    float* t = d; d = dn; dn = t;
  }
  return loss;
}

int b1_predict(const int8_t* x, float* logits) {
  const int8_t* lat = run_prefix(S.m, x, S.cfg.split);
  latent_to_float(lat, S.act[0]);
  forward_suffix();
  memcpy(logits, S.logits, sizeof(float) * (size_t)S.m->n_out);
  return nm_argmax_masked(S.logits, S.known, S.m->n_out);
}

/* ------------------------------------------------------------------ */
/* replay buffer                                                        */
/* ------------------------------------------------------------------ */
static uint8_t* entry_ptr(int i) { return S.buf + (size_t)i * S.entry_bytes; }

static void store_latent(int slot, const int8_t* lat, int label) {
  uint8_t* e = entry_ptr(slot);
  if (S.cfg.bits == 32) {
    float* f = (float*)e;
    for (int i = 0; i < S.lat_n; i++) f[i] = S.lat_s * (float)((int32_t)lat[i] - S.lat_zp);
  } else if (S.cfg.bits == 8) {
    memcpy(e, lat, (size_t)S.lat_n);
  } else {
    nm_pack_codes(lat, S.lat_n, S.cfg.bits, e);
  }
  S.buf_lab[slot] = (uint8_t)label;
}

static void load_entry_float(int slot, float* out) {
  const uint8_t* e = entry_ptr(slot);
  if (S.cfg.bits == 32) { memcpy(out, e, sizeof(float) * (size_t)S.lat_n); return; }
  int8_t* q = g_i8a;    /* free while training the suffix */
  if (S.cfg.bits == 8) memcpy(q, e, (size_t)S.lat_n);
  else nm_unpack_codes(e, S.lat_n, S.cfg.bits, q);
  latent_to_float(q, out);
}

int b1_buffer_count_class(int cls) {
  int n = 0;
  for (int i = 0; i < S.count; i++) n += S.buf_lab[i] == cls;
  return n;
}

/* squared distance of entry to its class mean (computed in float) */
static float entry_dist_to_mean(int slot, const float* mean) {
  float* tmp = S.scr0;
  load_entry_float(slot, tmp);
  float d = 0.0f;
  for (int i = 0; i < S.lat_n; i++) { const float e = tmp[i] - mean[i]; d += e * e; }
  return d;
}

static void class_mean(int cls, float* mean) {
  memset(mean, 0, sizeof(float) * (size_t)S.lat_n);
  int n = 0;
  float* tmp = S.scr0;
  for (int i = 0; i < S.count; i++) {
    if (S.buf_lab[i] != cls) continue;
    load_entry_float(i, tmp);
    for (int k = 0; k < S.lat_n; k++) mean[k] += tmp[k];
    n++;
  }
  if (n) for (int k = 0; k < S.lat_n; k++) mean[k] /= (float)n;
}

static void remove_slot(int slot) {
  const int last = S.count - 1;
  if (slot != last) {
    memcpy(entry_ptr(slot), entry_ptr(last), (size_t)S.entry_bytes);
    S.buf_lab[slot] = S.buf_lab[last];
  }
  S.count--;
}

/* evict one entry from the class with the most entries */
static void evict_one(void) {
  int counts[B1_MAX_OUT] = {0};
  for (int i = 0; i < S.count; i++) counts[S.buf_lab[i]]++;
  int cls = 0;
  for (int c = 1; c < B1_MAX_OUT; c++) if (counts[c] > counts[cls]) cls = c;
  if (S.cfg.evict == 1) {
    /* herding-style: drop the entry farthest from the class mean */
    float* mean = S.scr1;
    class_mean(cls, mean);
    int worst = -1; float wd = -1.0f;
    for (int i = 0; i < S.count; i++) {
      if (S.buf_lab[i] != cls) continue;
      const float d = entry_dist_to_mean(i, mean);
      if (d > wd) { wd = d; worst = i; }
    }
    if (worst >= 0) remove_slot(worst);
  } else {
    int k = nm_rng_int(&S.rng, counts[cls]);
    for (int i = 0; i < S.count; i++) if (S.buf_lab[i] == cls && k-- == 0) { remove_slot(i); break; }
  }
}

static void insert_entry(const int8_t* lat, int label) {
  if (S.cap <= 0) return;
  if (S.count >= S.cap) evict_one();
  store_latent(S.count, lat, label);
  S.count++;
}

/* fill from the flash exemplar pool, class balanced. The pool is stored in
   herding order per class (export_b1.py), so evict=1 takes the first q;
   evict=0 picks a random q-subset. */
static void fill_from_pool(void) {
  const b1_model_t* m = S.m;
  S.count = 0;
  if (S.cap <= 0 || S.cfg.policy == 0) return;
  const int q = S.cap / m->n_base;
  for (int c = 0; c < m->n_base; c++) {
    int idx[256]; int n = 0;
    for (int i = 0; i < m->n_pool && n < 256; i++) if (m->pool_labels[i] == c) idx[n++] = i;
    if (S.cfg.evict == 0) {
      for (int i = n - 1; i > 0; i--) { int j = nm_rng_int(&S.rng, i + 1); int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    }
    const int take = q < n ? q : n;
    for (int k = 0; k < take; k++) {
      const int8_t* x = m->pool_data + (size_t)idx[k] * m->C * m->T;
      const int8_t* lat = run_prefix(m, x, S.cfg.split);
      store_latent(S.count, lat, c);
      S.count++;
    }
  }
}

/* ------------------------------------------------------------------ */
/* configure                                                            */
/* ------------------------------------------------------------------ */
static void reset_params(void) {
  const b1_model_t* m = S.m;
  for (int j = 0; j < S.n_tr_conv; j++) {
    const int li = S.first_tr + j;
    const nm_qconv1d_t* L = &m->conv[li];
    const int nw = L->cout * L->cin * L->k;
    for (int i = 0; i < nw; i++) S.cw[li][i] = (float)L->w_q[i] * L->s_w[i / (L->cin * L->k)];
    for (int o = 0; o < L->cout; o++) S.cb[li][o] = L->b_f[o];
    memset(S.cgw[li], 0, 4u * nw); memset(S.cvw[li], 0, 4u * nw);
    memset(S.cgb[li], 0, 4u * L->cout); memset(S.cvb[li], 0, 4u * L->cout);
  }
  const int nd = m->d_out * m->d_in;
  for (int i = 0; i < nd; i++) S.dw[i] = (float)m->d_wq[i] * m->d_sw[i / m->d_in];
  for (int o = 0; o < m->d_out; o++) S.db[o] = m->d_bf[o];
  memset(S.dgw, 0, 4u * nd); memset(S.dvw, 0, 4u * nd);
  memset(S.dgb, 0, 4u * m->d_out); memset(S.dvb, 0, 4u * m->d_out);
}

int b1_configure(const b1_model_t* m, const b1_cfg_t* cfg, uint8_t* arena, uint32_t budget, b1_mem_t* mem) {
  memset(&S, 0, sizeof(S));
  S.m = m; S.cfg = *cfg;
  if (cfg->split < 0 || cfg->split > m->n_conv + 1) return -2;
  if (!(cfg->bits == 32 || cfg->bits == 8 || cfg->bits == 4 || cfg->bits == 2 || cfg->bits == 1)) return -2;
  nm_rng_seed(&S.rng, cfg->seed);
  for (int j = 0; j < m->n_out; j++) S.known[j] = (uint8_t)(j < m->n_base);

  /* latent geometry */
  if (cfg->split == 0) { S.lat_C = m->C; S.lat_T = m->T; S.lat_s = m->in_scale; S.lat_zp = m->in_zp; }
  else if (cfg->split <= m->n_conv) {
    const nm_qconv1d_t* L = &m->conv[cfg->split - 1];
    S.lat_C = L->cout; S.lat_T = m->len_out[cfg->split - 1]; S.lat_s = L->s_out; S.lat_zp = L->zp_out;
  } else {
    const nm_qconv1d_t* L = &m->conv[m->n_conv - 1];
    S.lat_C = L->cout; S.lat_T = 1; S.lat_s = L->s_out; S.lat_zp = L->zp_out;
  }
  S.lat_n = S.lat_C * S.lat_T;
  S.first_tr = cfg->split;
  S.n_tr_conv = cfg->split <= m->n_conv ? m->n_conv - cfg->split : 0;
  if (S.lat_n > B1_I8_SCRATCH) return -2;

  bump_t b = { arena, budget, 0, 0 };
  b1_mem_t mm; memset(&mm, 0, sizeof(mm));
  mm.budget = budget;
  uint32_t ntr = 0;
  /* params */
  uint32_t o0 = b.off;
  for (int j = 0; j < S.n_tr_conv; j++) {
    const int li = S.first_tr + j; const nm_qconv1d_t* L = &m->conv[li];
    const uint32_t nw = (uint32_t)(L->cout * L->cin * L->k);
    S.cw[li] = (float*)bump(&b, 4 * nw); S.cb[li] = (float*)bump(&b, 4 * L->cout);
    ntr += nw + (uint32_t)L->cout;
  }
  S.dw = (float*)bump(&b, 4u * m->d_out * m->d_in); S.db = (float*)bump(&b, 4u * m->d_out);
  ntr += (uint32_t)(m->d_out * m->d_in + m->d_out);
  mm.params_w = b.off - o0; o0 = b.off;
  for (int j = 0; j < S.n_tr_conv; j++) {
    const int li = S.first_tr + j; const nm_qconv1d_t* L = &m->conv[li];
    const uint32_t nw = (uint32_t)(L->cout * L->cin * L->k);
    S.cgw[li] = (float*)bump(&b, 4 * nw); S.cgb[li] = (float*)bump(&b, 4 * L->cout);
  }
  S.dgw = (float*)bump(&b, 4u * m->d_out * m->d_in); S.dgb = (float*)bump(&b, 4u * m->d_out);
  mm.params_g = b.off - o0; o0 = b.off;
  for (int j = 0; j < S.n_tr_conv; j++) {
    const int li = S.first_tr + j; const nm_qconv1d_t* L = &m->conv[li];
    const uint32_t nw = (uint32_t)(L->cout * L->cin * L->k);
    S.cvw[li] = (float*)bump(&b, 4 * nw); S.cvb[li] = (float*)bump(&b, 4 * L->cout);
  }
  S.dvw = (float*)bump(&b, 4u * m->d_out * m->d_in); S.dvb = (float*)bump(&b, 4u * m->d_out);
  mm.params_v = b.off - o0; o0 = b.off;
  /* activations: latent + each trainable conv output + head vectors + 2 scratch */
  int maxact = S.lat_n;
  S.act[0] = (float*)bump(&b, 4u * S.lat_n);
  for (int j = 0; j < S.n_tr_conv; j++) {
    const int li = S.first_tr + j;
    const int n = m->conv[li].cout * m->len_out[li];
    S.act[j + 1] = (float*)bump(&b, 4u * n);
    if (n > maxact) maxact = n;
  }
  S.gap = (float*)bump(&b, 4u * m->d_in);
  S.dgap = (float*)bump(&b, 4u * m->d_in);
  S.logits = (float*)bump(&b, 4u * m->n_out);
  S.dlogits = (float*)bump(&b, 4u * m->n_out);
  S.scr0 = (float*)bump(&b, 4u * maxact);
  S.scr1 = (float*)bump(&b, 4u * maxact);
  mm.acts = b.off - o0; o0 = b.off;
  S.new_raw = (int8_t*)bump(&b, (uint32_t)(B1_MAX_NEW * m->C * m->T));
  mm.new_raw = b.off - o0; o0 = b.off;
  mm.required_min = b.off;
  mm.n_trainable = ntr;
  mm.latent_n = (uint32_t)S.lat_n;

  if (cfg->bits == 32) S.entry_bytes = 4 * S.lat_n;
  else if (cfg->bits == 8) S.entry_bytes = S.lat_n;
  else S.entry_bytes = nm_pack_bytes(S.lat_n, cfg->bits);
  mm.entry_bytes = (uint32_t)S.entry_bytes + 1u;

  if (b.fail) { mm.used = b.off; S.mem = mm; if (mem) *mem = mm; return -1; }

  /* replay buffer gets whatever remains */
  uint32_t rem = budget > b.off + 4u ? budget - b.off - 4u : 0;
  int cap = cfg->policy == 0 ? 0 : (int)(rem / mm.entry_bytes);
  if (cfg->cap_limit > 0 && cap > cfg->cap_limit) cap = cfg->cap_limit;
  if (cap > 4096) cap = 4096;
  S.cap = cap;
  S.buf_lab = (uint8_t*)bump(&b, (uint32_t)cap);
  S.buf = (uint8_t*)bump(&b, (uint32_t)cap * (uint32_t)S.entry_bytes);
  mm.replay = b.off - o0;
  mm.capacity = (uint32_t)cap;
  mm.used = b.off;

  reset_params();
  fill_from_pool();
  mm.filled = (uint32_t)S.count;
  S.mem = mm;
  if (mem) *mem = mm;
  S.n_new = 0; S.new_cls = -1;
  return 0;
}

/* ------------------------------------------------------------------ */
/* teaching                                                             */
/* ------------------------------------------------------------------ */
int b1_add_example(int cls, const int8_t* x) {
  const b1_model_t* m = S.m;
  if (cls < 0 || cls >= m->n_out) return -1;
  if (S.new_cls != cls) { S.new_cls = cls; S.n_new = 0; }
  if (S.n_new >= B1_MAX_NEW) return -2;
  memcpy(S.new_raw + (size_t)S.n_new * m->C * m->T, x, (size_t)m->C * m->T);
  S.n_new++;
  return S.n_new;
}

/* augment a raw int8 input into g_i8b (time warp + amplitude + noise) */
static const int8_t* augment(const int8_t* x) {
  const b1_model_t* m = S.m;
  const int C = m->C, T = m->T;
  const float stretch = 0.9f + 0.2f * nm_rng_uniform(&S.rng);
  const float shift = -3.0f + 6.0f * nm_rng_uniform(&S.rng);
  const float amp = 0.85f + 0.3f * nm_rng_uniform(&S.rng);
  for (int t = 0; t < T; t++) {
    float src = ((float)t - 0.5f * (float)(T - 1)) * stretch + 0.5f * (float)(T - 1) + shift;
    if (src < 0.0f) src = 0.0f;
    if (src > (float)(T - 1)) src = (float)(T - 1);
    int i0 = (int)floorf(src); int i1 = i0 + 1 < T ? i0 + 1 : T - 1; float a = src - (float)i0;
    for (int c = 0; c < C; c++) {
      const float v0 = nm_dequant(x[c * T + i0], m->in_scale, m->in_zp);
      const float v1 = nm_dequant(x[c * T + i1], m->in_scale, m->in_zp);
      const float v = (v0 + a * (v1 - v0)) * amp + 0.05f * nm_rng_normal(&S.rng);
      g_i8b[c * T + t] = nm_quant(v, m->in_scale, m->in_zp);
    }
  }
  return g_i8b;
}

static void apply_update(float inv_batch) {
  const b1_model_t* m = S.m;
  const float lr = S.cfg.lr, mu = S.cfg.momentum, wd = S.cfg.wd;
  for (int j = 0; j < S.n_tr_conv; j++) {
    const int li = S.first_tr + j; const nm_qconv1d_t* L = &m->conv[li];
    nm_sgd_momentum(S.cw[li], S.cgw[li], S.cvw[li], L->cout * L->cin * L->k, lr, mu, wd, inv_batch);
    nm_sgd_momentum(S.cb[li], S.cgb[li], S.cvb[li], L->cout, lr, mu, 0.0f, inv_batch);
  }
  nm_sgd_momentum(S.dw, S.dgw, S.dvw, m->d_out * m->d_in, lr, mu, wd, inv_batch);
  nm_sgd_momentum(S.db, S.dgb, S.dvb, m->d_out, lr, mu, 0.0f, inv_batch);
}

/* draw a replay slot according to the policy; -1 if none */
static int draw_replay(int exclude_cls) {
  if (S.count == 0) return -1;
  if (S.cfg.policy == 1) {
    for (int tries = 0; tries < 8; tries++) {
      int i = nm_rng_int(&S.rng, S.count);
      if (S.buf_lab[i] != exclude_cls) return i;
    }
    return -1;
  }
  /* class-balanced: pick a known class uniformly, then an entry of it */
  int classes[B1_MAX_OUT]; int nc = 0;
  int counts[B1_MAX_OUT] = {0};
  for (int i = 0; i < S.count; i++) counts[S.buf_lab[i]]++;
  for (int c = 0; c < B1_MAX_OUT; c++) if (counts[c] && c != exclude_cls) classes[nc++] = c;
  if (!nc) return -1;
  const int c = classes[nm_rng_int(&S.rng, nc)];
  int k = nm_rng_int(&S.rng, counts[c]);
  for (int i = 0; i < S.count; i++) if (S.buf_lab[i] == c && k-- == 0) return i;
  return -1;
}

int b1_train_class(int cls, b1_train_stats_t* st) {
  const b1_model_t* m = S.m;
  b1_train_stats_t z; memset(&z, 0, sizeof(z));
  if (cls != S.new_cls || S.n_new == 0) return -1;
  const uint32_t t0 = now_us();
  const int new_class = !S.known[cls];
  S.known[cls] = 1;

  /* head row. A brand-new class starts from imprinting (or zero). A class the board already
     knows (re-teaching, e.g. a base gesture taught again with this board's own sensor) keeps
     its row and, with imprint, moves halfway to the imprinted row. The recorded-data sweeps
     only teach new classes, so this branch does not change their results. */
  if (new_class || S.cfg.imprint) {
    float* wrow = S.dw + (size_t)cls * m->d_in;
    if (new_class) { memset(wrow, 0, 4u * m->d_in); S.db[cls] = 0.0f; }
    /* mean embedding of the new examples and the old-class logits it produces */
    float emb[64]; memset(emb, 0, sizeof(emb));
    for (int e = 0; e < S.n_new; e++) {
      const int8_t* lat = run_prefix(m, S.new_raw + (size_t)e * m->C * m->T, S.cfg.split);
      latent_to_float(lat, S.act[0]);
      forward_suffix();
      for (int i = 0; i < m->d_in && i < 64; i++) emb[i] += S.gap[i] / (float)S.n_new;
    }
    float lmax = -1e30f, lmean = 0.0f, avg = 0.0f; int nk = 0;
    for (int j = 0; j < m->n_out; j++) {
      if (!S.known[j] || j == cls) continue;
      const float* w = S.dw + (size_t)j * m->d_in;
      float r = S.db[j], n2 = 0.0f;
      for (int i = 0; i < m->d_in; i++) { r += w[i] * emb[i]; n2 += w[i] * w[i]; }
      if (r > lmax) lmax = r;
      lmean += r; avg += sqrtf(n2); nk++;
    }
    lmean = nk ? lmean / (float)nk : 0.0f;
    avg = nk ? avg / (float)nk : 1.0f;
    if (S.cfg.imprint) {
      /* weight imprinting: row = mean embedding scaled to the average old-row norm,
         bias so the mean new embedding ties with the best old class, minus an optional margin
         (a fraction of the best-to-mean old-logit gap) so the newest class does not win every
         ambiguous input */
      float nrm = 0.0f;
      for (int i = 0; i < m->d_in && i < 64; i++) nrm += emb[i] * emb[i];
      nrm = sqrtf(nrm) + 1e-6f;
      const float keep = new_class ? 0.0f : 0.5f;   /* share of the old row kept when re-teaching */
      float s = 0.0f;
      for (int i = 0; i < m->d_in && i < 64; i++) {
        const float w = emb[i] / nrm * avg; s += w * emb[i];
        wrow[i] = keep * wrow[i] + (1.0f - keep) * w;
      }
      const float b_imp = lmax - s - S.cfg.imprint_margin * (lmax - lmean);
      S.db[cls] = keep * S.db[cls] + (1.0f - keep) * b_imp;
    } else {
      /* zero row; bias = mean old logit at the new embedding (neutral start) */
      S.db[cls] = lmean;
    }
  }

  uint32_t t_prefix = 0, t_fb = 0, t_upd = 0;
  float loss_acc = 0.0f;
  const int use_replay = S.cfg.policy != 0 && S.count > 0;
  for (int step = 0; step < S.cfg.steps; step++) {
    int nb = 0; float lsum = 0.0f;
    for (int i = 0; i < S.cfg.b_new; i++) {
      const int e = nm_rng_int(&S.rng, S.n_new);
      uint32_t a = now_us();
      const int8_t* x = S.new_raw + (size_t)e * m->C * m->T;
      if (S.cfg.aug) x = augment(x);
      const int8_t* lat = run_prefix(m, x, S.cfg.split);
      latent_to_float(lat, S.act[0]);
      uint32_t b = now_us(); t_prefix += b - a;
      forward_suffix();
      lsum += backward_suffix(cls);
      t_fb += now_us() - b; nb++;
    }
    if (use_replay) {
      for (int i = 0; i < S.cfg.b_rep; i++) {
        const int slot = draw_replay(cls);
        if (slot < 0) break;
        uint32_t a = now_us();
        load_entry_float(slot, S.act[0]);
        forward_suffix();
        lsum += backward_suffix(S.buf_lab[slot]);
        t_fb += now_us() - a; nb++;
      }
    }
    uint32_t a = now_us();
    apply_update(1.0f / (float)nb);
    t_upd += now_us() - a;
    loss_acc = lsum / (float)nb;
  }

  /* remember the taught examples (un-augmented) in the replay buffer */
  uint32_t a = now_us();
  if (S.cfg.policy != 0) {
    /* re-teaching a known class: the new examples replace what the buffer held for it.
       Otherwise they would be the entries farthest from the old class mean and the first
       to be evicted (evict=1). Walk down so remove_slot's swap-with-last stays correct. */
    if (!new_class)
      for (int i = S.count - 1; i >= 0; i--) if (S.buf_lab[i] == cls) remove_slot(i);
    for (int e = 0; e < S.n_new; e++) {
      const int8_t* lat = run_prefix(m, S.new_raw + (size_t)e * m->C * m->T, S.cfg.split);
      int8_t tmp[B1_I8_SCRATCH];
      memcpy(tmp, lat, (size_t)S.lat_n);
      insert_entry(tmp, cls);
    }
  }
  const uint32_t t_ins = now_us() - a;
  S.mem.filled = (uint32_t)S.count;
  S.n_new = 0; S.new_cls = -1;

  z.t_total_us = now_us() - t0; z.t_prefix_us = t_prefix; z.t_fwd_bwd_us = t_fb;
  z.t_update_us = t_upd; z.t_insert_us = t_ins; z.last_loss = loss_acc; z.steps = S.cfg.steps;
  if (st) *st = z;
  return 0;
}

/* ------------------------------------------------------------------ */
void b1_preprocess(const b1_model_t* m, const float* raw, int n, float* scratch, int8_t* out) {
  nm_resample_linear(raw, n, m->C, scratch, m->T);
  if (m->amp_target > 0.0f && m->C == 6) {
    /* scale the movement (not gravity / the hold) to a fixed intensity, so a gentle and a vigorous
       performance of the same gesture give the same input. Channels 0-2 acc (g), 3-5 gyro (rad/s). */
    float mean[3], ea = 0.0f, eg = 0.0f;
    for (int c = 0; c < 3; c++) {
      float sum = 0.0f;
      for (int t = 0; t < m->T; t++) sum += scratch[c * m->T + t];
      mean[c] = sum / (float)m->T;
      for (int t = 0; t < m->T; t++) { const float dv = scratch[c * m->T + t] - mean[c]; ea += dv * dv; }
    }
    for (int c = 3; c < 6; c++)
      for (int t = 0; t < m->T; t++) { const float gv = scratch[c * m->T + t]; eg += gv * gv; }
    ea /= (float)m->T; eg /= (float)m->T;
    const float inten = sqrtf(ea / (m->amp_acc_ref * m->amp_acc_ref) + eg / (m->amp_gyro_ref * m->amp_gyro_ref));
    float gain = m->amp_target / (inten > 1e-6f ? inten : 1e-6f);
    if (gain > m->amp_gmax) gain = m->amp_gmax;
    if (gain < 1.0f / m->amp_gmax) gain = 1.0f / m->amp_gmax;
    for (int c = 0; c < 3; c++)
      for (int t = 0; t < m->T; t++) scratch[c * m->T + t] = mean[c] + gain * (scratch[c * m->T + t] - mean[c]);
    for (int c = 3; c < 6; c++)
      for (int t = 0; t < m->T; t++) scratch[c * m->T + t] *= gain;
  }
  for (int c = 0; c < m->C; c++)
    for (int t = 0; t < m->T; t++) {
      const float v = (scratch[c * m->T + t] - m->norm_mean[c]) / m->norm_std[c];
      out[c * m->T + t] = nm_quant(v, m->in_scale, m->in_zp);
    }
}
