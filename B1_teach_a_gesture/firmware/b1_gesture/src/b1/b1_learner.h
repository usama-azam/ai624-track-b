/*
 * B1 continual learner: int8 frozen prefix (conv layers 1..split) +
 * float32 trainable suffix (conv split+1..L, GAP, dense head) trained on the
 * device with SGD+momentum, plus a replay buffer that lives entirely inside a
 * fixed SRAM "learning budget" arena.
 *
 * Split convention (L = number of conv layers):
 *   split = 0      raw replay: store the int8 network input, train everything
 *   split = i      latent replay after conv i (1..L)
 *   split = L+1    latent replay after global-average-pool: train the head only
 *
 * The same file is compiled for the Nano and into the host DLL (b1_host.dll).
 */
#ifndef B1_LEARNER_H
#define B1_LEARNER_H

#include <stdint.h>
#include <stddef.h>
#include "../nanoml/nm_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

#define B1_MAX_CONV 6
#define B1_MAX_OUT 20
#define B1_NAME_LEN 16
#define B1_MAX_NEW 8         /* max teaching examples per gesture */

typedef struct {
  nm_qconv1d_t conv[B1_MAX_CONV];
  int len_in[B1_MAX_CONV], len_out[B1_MAX_CONV];
  int n_conv, C, T, n_out, n_base;
  float in_scale; int32_t in_zp;
  const float* norm_mean; const float* norm_std;
  /* blob version 2 only (0 = off, version 1 blobs): per-gesture intensity normalisation in b1_preprocess.
     I = sqrt(mean_t|acc - mean(acc)|^2 / amp_acc_ref^2 + mean_t|gyro|^2 / amp_gyro_ref^2);
     gain = clamp(amp_target / I, 1 / amp_gmax, amp_gmax); acc -> mean + gain * (acc - mean), gyro -> gain * gyro */
  float amp_target, amp_gmax, amp_acc_ref, amp_gyro_ref;
  /* dense head (int8 + per-row scale) */
  int d_in, d_out; int32_t d_zp_in; float d_s_in;
  const int8_t* d_wq; const float* d_sw; const float* d_bf;
  const char* names;           /* n_out * B1_NAME_LEN */
  int n_pool; const uint8_t* pool_labels; const int8_t* pool_data;
} b1_model_t;

typedef struct {
  int split;          /* see above */
  int bits;           /* replay storage: 32 (float), 8, 4, 2 */
  int policy;         /* 0 = no replay, 1 = uniform draw, 2 = class-balanced draw */
  int evict;          /* 0 = random selection/eviction, 1 = herding (nearest class mean) */
  int steps;          /* SGD steps per taught gesture */
  int b_new, b_rep;   /* new / replay samples per step */
  int aug;            /* augment new examples (time warp, scale, noise) */
  int imprint;        /* init new head row from mean embedding */
  float lr, momentum, wd;
  uint32_t seed;
  int cap_limit;      /* optional cap on replay entries (0 = fill budget) */
  float imprint_margin; /* imprinted bias starts this fraction of (best - mean old logit) below the best old
                          class at the new examples' mean embedding; 0 = tie with the best (original) */
} b1_cfg_t;

typedef struct {
  /* bytes inside the learning arena */
  uint32_t budget;
  uint32_t params_w, params_g, params_v;  /* trainable weights, grads, momentum */
  uint32_t acts;                           /* per-sample activations + backward scratch */
  uint32_t new_raw;                        /* raw storage of the gesture being taught */
  uint32_t replay;                         /* replay buffer incl. labels */
  uint32_t used;
  uint32_t entry_bytes;                    /* bytes per replay entry (incl. label) */
  uint32_t capacity;                       /* replay entries that fit */
  uint32_t filled;                         /* entries currently stored */
  uint32_t n_trainable;                    /* trainable parameters */
  uint32_t latent_n;                       /* values per latent */
  uint32_t required_min;                   /* bytes needed with zero replay entries */
} b1_mem_t;

typedef struct {
  uint32_t t_total_us, t_prefix_us, t_fwd_bwd_us, t_update_us, t_insert_us;
  float last_loss;
  int steps;
} b1_train_stats_t;

/* clock used for stage timing (micros); NULL -> zeros */
void b1_set_clock(uint32_t (*now_us)(void));

/* parse a model blob (see python/export_b1.py); returns 0 on success */
int b1_model_parse(b1_model_t* m, const uint8_t* blob, size_t len);

/* default configuration */
void b1_cfg_default(b1_cfg_t* c);

/* (re)configure the learner: resets to the pretrained model, plans memory in
   arena[0..budget), fills the replay buffer from the flash exemplar pool.
   returns 0 ok, -1 does not fit (mem->required_min > budget), -2 bad cfg  */
int b1_configure(const b1_model_t* m, const b1_cfg_t* cfg, uint8_t* arena, uint32_t budget, b1_mem_t* mem);

/* inference on a preprocessed int8 input [C][T] using the current (possibly
   adapted) model; logits for all n_out classes; returns argmax over known
   classes */
int b1_predict(const int8_t* x, float* logits);

/* pure int8 path of the pretrained network (baseline task 1) */
int b1_predict_int8_baseline(const b1_model_t* m, const int8_t* x, float* logits);

/* add one teaching example (preprocessed int8 input) for class `cls` */
int b1_add_example(int cls, const int8_t* x);
/* train on the collected examples of class `cls`; inserts them into the
   replay buffer afterwards and marks the class known */
int b1_train_class(int cls, b1_train_stats_t* st);

/* known-class mask (n_out bytes) and current memory plan */
const uint8_t* b1_known_mask(void);
const b1_mem_t* b1_mem(void);
const b1_cfg_t* b1_cfg(void);
int b1_buffer_count_class(int cls);

/* preprocessing: raw row-major [n][C] (acc g, gyro rad/s, 6DMG axes) ->
   int8 [C][T]; scratch must hold C*T floats */
void b1_preprocess(const b1_model_t* m, const float* raw, int n, float* scratch, int8_t* out);

#ifdef __cplusplus
}
#endif
#endif
