# B1 — Teach-a-Gesture: on-device continual learning under 256 KB

Everything after the host sends a label runs on the Nano: IMU capture, motion-threshold
segmentation, preprocessing, int8 inference, float32 back-propagation, SGD+momentum, replay.

## Layout
```
firmware/b1_gesture/          Arduino sketch (open b1_gesture.ino in Arduino IDE)
  config.h                    learning budget, default learner config, segmentation, axis map
  src/b1/b1_learner.{h,c}     the on-device learner (latent replay, memory planner, SGD)
  src/b1/model_blob.h         generated: int8 network + exemplar pool (flash)
  src/nanoml/                 shared kernels (synced from common/nanoml)
python/
  data6dmg.py                 6DMG loader + fixed split (14 pre-train users, 7 visitors)
  train_base.py               Task 1: train plain 1-D CNN, int8 export (PTQ or --qat-epochs)
  prune_b1.py                 Task 4b: structured channel pruning + QAT
  b1sim.py / host/b1_host.c   firmware learner compiled for the PC (zig cc DLL)
  protocol.py                 7-visitor teaching protocol through the firmware learner
  experiments.py              Tasks 2-4 sweeps at a fixed budget + report (results/b1_report.md)
  b1_serial.py                serial link to the board
  device_check.py             Task 1 on-device numbers: SRAM, per-layer latency, host/device agreement
  device_protocol.py          the full protocol run ON the board (injected visitor data) + agreement
  calibrate_axes_static.py    IMU axis map + gyro bias from 4 held poses, checked per pose (used)
  calibrate_axes.py           first attempt: gesture-correlation axis map (inconclusive, kept for the report)
  teach_console.py            Task 5: live teach-and-recognise loop (demo)
models/<name>/                model.pt, model_blob.bin, export.json, base_results.json
results/                      b1_runs.jsonl, b1_report.md, figs/, device JSONs, live logs
```

## Network (baseline "wide", plain 1-D CNN, no depthwise/recurrence/attention)
input 6×64 (acc xyz [g], gyro yaw/pitch/roll [rad/s], resampled to 64 steps, per-channel z-score)
→ conv5/2 16 → conv5/2 24 → conv3/2 32 → conv3/1 48 (BN folded, ReLU) → GAP → dense 20 (14 used before teaching).
10,412 params, 102.7 k MACs. Int8: per-channel symmetric weights, per-tensor asymmetric activations.

Split points for replay: `0` raw input, `1..4` after conv*i*, `5` after GAP (head only).

## Run it — Arduino IDE (upload the firmware)
1. Plug the Nano (with or without the shield) into USB.
2. Arduino IDE → **File → Open** → `B1_teach_a_gesture/firmware/b1_gesture/b1_gesture.ino`.
3. **Tools → Board → Arduino Mbed OS Nano Boards → Arduino Nano 33 BLE**, **Tools → Port** → the Nano's COM port.
4. Click **Upload** (→). First compile takes a few minutes. Expect
   `Sketch uses ~355 KB … Global variables use ~241 KB` (171 KB of that is the learning arena and 32 KB the
   main-thread stack, which Mbed allocates statically; numbers of 2026-12-17, `results/b1_device_check_20261217_140003.json`).
5. **Tools → Serial Monitor**, 115200 baud, *Newline*. You should see `B1 Teach-a-Gesture ready`, a `PLAN {...}`
   line (memory plan of the learner) and `MEM {...}`. Type `INFO`, `MEM`, `PROFILE`.
   Close the Serial Monitor before running any Python tool (only one program can own the port).

If upload cannot find the board: double-tap the reset button and pick the new port.

## Run it — Python (from `B1_teach_a_gesture/python`)
```
python data6dmg.py                       # builds data/processed cache (needs data/raw/Motion Gesture/mat/matR)
python train_base.py --name wide         # Task 1 baseline (PTQ); add --to-firmware to write model_blob.h
python train_base.py --name wide_qat --qat-epochs 30 --to-firmware   # QAT model (current firmware default)
python prune_b1.py --keep 0.67 --name pruned67                        # Task 4b
python experiments.py                    # all host sweeps at the fixed 175,104 B budget, then results/b1_report.md
```
With the board connected:
```
python device_check.py                   # Task 1 device numbers + host/device agreement
python calibrate_axes_static.py --apply  # IMU axis map + gyro bias from 4 held poses (paste lines into config.h)
python device_protocol.py --visitor C1 --split 3 --bits 4 --n-test 200   # protocol ON the board
python teach_console.py                  # live demo: 'teach twist_cw', perform 5×, then test
```

## Measuring the learning budget (done 2026-11-20 on our board)
1. `config.h`: `#define B1_ENABLE_LEARNER 0`, upload, type `MEM`  →
   `data_bss 65,416 B, heap_peak 4,216 B, main_stack_peak 4,744 B (of 32 KB), free_now 191,488 B`.
2. Learning budget = 191,488 − 16 KB margin = **175,104 B (171 KB)** → `B1_LEARN_BUDGET 175104u` (fixed).
3. With the learner on: `data_bss 241,008 B`, `free_now 15,360 B`, stack peak 5.3 KB → the plan fits with margin.
All host sweeps use the same budget: `python experiments.py --budget 175104` (the default).

## Device measurements (Nano 33 BLE Sense, 64 MHz, results/b1_device_*.json)
| measurement | value |
|---|---|
| flash / static RAM (learner on) | 355,032 B / 241,008 B |
| int8 inference (4 convs + GAP + dense) | 58.7 ms (conv1 10.4, conv2 16.3, conv3 10.7, conv4 21.0 ms) ≈ 37 cycles/MAC |
| adapted model inference (int8 prefix + float conv4/head) | 52.1 ms |
| preprocessing (resample + normalise + quantise, 1 s gesture) | 1.1 ms |
| host vs device, 150 visitor samples | **100 % identical predictions**, max |Δlogit| 5e-5, accuracy 94 % both |
| teaching on device, visitor C1, split conv3, 4-bit | 36–37 s per gesture (60 SGD steps × 16 samples) |
| device vs host after teaching all 6 gestures | identical losses (4 decimals), **100 % prediction agreement**, balanced 0.776 |
| learner memory plan (device == host) | W/G/V 22,544 B each, acts 6,176 B, new raw 3,072 B, replay 98,122 B → 749 entries × 131 B |

Re-check 2026-12-05 (same firmware re-uploaded): 150/150 identical predictions, max |Δlogit| 5e-5, int8 59.2 ms
(results/b1_device_check_20261205_121538.json); protocol C1 / conv3 / 4-bit: teaching 36.6–38.1 s per gesture, losses
equal to the host's, 200/200 agreement, balanced 0.776 (old 0.91, taught 0.642, twist mirror confusion 0.56)
(results/b1_device_protocol_C1_s3_b4_20261205_122458.json). Both device scripts now default to `--model wide_qat`,
the model compiled into the firmware; against the PTQ `wide` model agreement drops to 95 % / 75 % (the two
`*_WRONG_host_model_wide.json` files are that mistake, kept for reference).

## IMU axis calibration (2026-11-21)
The 6DMG convention was read off the dataset itself (static parts of pre-train gestures): gravity on +ay at rest,
nose-up moves it to -az, a clockwise twist moves it to -ax; turning right gives negative yaw, nose-up positive pitch,
clockwise twist positive roll.
1. *Gesture correlation* (`calibrate_axes.py`, 4 gestures × 3): inconclusive. The best candidate maps scored
   0.097 / 0.094 / 0.092 (acc) and 0.174 / 0.169 (gyro), effectively tied; segmentation missed 5 of 12 windows.
2. *Held poses* (`calibrate_axes_static.py`: flat, nose up, twist clockwise, turn right; each pose checked and
   repeated until right): board +z = up, -y = front, +x = right. Every move's gyro rotation landed on the axis the
   accelerometer predicted (nose up 74° about x, twist 99° about y, turn 81° about z).
   → `AXIS 1 3 2 3 1 -2` (now `AXIS_*_DEFAULT` in config.h; the placeholder `1 2 3 / 3 1 2` swapped up/forward and
   had the wrong roll sign). The gyro zero-rate offset is 9.8 / 12.8 / 2.6 °/s (board x/y/z): it is now subtracted
   before mapping (`GYRO_BIAS_DPS`, run time `GBIAS`). results/b1_axis_map_static.json, b1_axis_poses.npz.
The on-device accuracy/agreement numbers above used injected 6DMG recordings, so they are unaffected by the map.

Labelled live run (needs a person): `python live_demo.py --teach all` (prompts each gesture, scores misses, false triggers, accuracy, teaching, forgetting and the twist pair; cues match `motion_guide/`).
With `--teach-base` it first re-teaches the 10 original gestures with the Nano (5 examples each), then teaches the new ones: `python live_demo.py --teach-only --teach-base --teach all` (about 25 min).
Same run driven from the 3D guide: `python live_web.py`, then open http://127.0.0.1:8765 and press Start. The page shows each gesture, counts you in and plays it; you do it with the animation and the board's answer appears on the page and in the terminal (results/b1_live_web_<time>.json + .log). Optimisation opportunity for the lineage: the int8 1-D conv is
plain C at -Os (37 cycles/MAC); the B2 im2col + SMLAD kernel reached 6–12 cycles/MAC.

## Live segmentation (changed 2026-12-05)
The board starts a gesture when the motion energy (|gyro| in rad/s + 2·| |acc| − 1 g |) stays above 1.2 for
**25 ms**, and ends it when the energy stays below 0.6 for **250 ms**. A new start is ignored for **500 ms** after a
gesture ends, and segments shorter than **200 ms** are rejected. The times are measured with `micros()`. They were
sample counts (3 on, 15 off = "126 ms") written for the nominal 119 Hz rate, but the LSM9DS1 delivers about 99 Hz, so
the end came after about 150 ms. That cut pokes, V and X at their turn-around points into two gestures. The 6DMG
pokes take about 1.1 s and circles about 1.6 s (`motion_guide/B1_motion_guide_3d.html`); `SEG_MAX_LEN` 300 samples
(about 3 s) covers them. Each detection now prints `dur_ms`.
While teaching, segments shorter than **400 ms** are not kept as examples (`SEG_TEACH_MIN_MS`; the board prints
`SEGREJECT ... (too short to teach)` and waits for another repetition). In the 2026-12-05 demo two 0.2 s bumps from
picking the board up were kept as examples; real gestures there lasted 0.77–1.84 s.
After each teaching example the board ignores all movement for **2 s**, and until it has been still for 0.3 s
(`SEG_TEACH_GAP_MS`). Then it prints `TEACHREADY` and the demo shows GO. This keeps the return to the start position
from being saved as the next example. In the evening run, 5 "examples" were often captured 1–2 s apart, which
means some were return strokes. At run time use `SEG 1.2 0.6 25 250 500 200 400 2000`.

## Serial protocol (115200 baud, newline-terminated)
`PING · INFO · MEM · PROFILE · RESET · CFG split=3 bits=4 policy=2 evict=1 steps=60 lr=0.0003 bnew=4 brep=12 aug=1 imprint=1 seed=1234 cap=0 [margin=0.25]`
`TEACH <cls>` (live, 5 repetitions) · `CANCEL` · `LIVE 0|1` · `STREAM 0|1` (raw IMU) · `SEG on off on_ms off_ms [refract_ms min_ms teach_min_ms teach_gap_ms]` ·
`AXIS ax ay az gx gy gz` · `X <hex>` / `XB <hex>` (inference on injected preprocessed input) · `TEACHX <cls> <hex>` + `TRAIN <cls>` (injected teaching).
Gesture ids: 0–13 base (swipes, pokes, V, X), 14–17 circles, 18 twist_cw, 19 twist_ccw (`python teach_console.py` → `list`).

## Results (host = firmware learner compiled for the PC, 171 KB budget, 7 visitors) — results/b1_report.md
| step | change | replay samples | balanced | old | taught |
|---|---|---|---|---|---|
| T1 | int8 baseline (PTQ), visitors' base gestures | – | 90.1 % acc | | |
| T2 | no replay, train everything | 0 | 0.118 | 0.050 | 0.187 |
| T2 | no replay, head only | 0 | 0.486 | 0.514 | 0.458 |
| T3 | raw replay, float32 storage (full net trains: 140 KB) | 22 | 0.758 | 0.832 | 0.683 |
| T3 | latent replay @conv3, float32 | 95 | 0.684 | 0.836 | 0.531 |
| T3 | latent replay @GAP (head only), float32 | 824 | 0.633 | 0.865 | 0.401 |
| T4a | raw replay, int8 / 4-bit | 90 / 178 | 0.772 / 0.773 | 0.87 | 0.67 |
| T4b | pruned −52 % params + QAT, trained in full, int8 raw replay | 268 | 0.713 | 0.856 | 0.570 |
| T4b | QAT wide, latent @conv3, 4-bit (**firmware default**) | 749 | **0.766** | 0.872 | 0.660 |
Memory wall: full-network training = 140 KB (weights+grads+momentum 125 KB is the dominant term); at the
earlier 96 KB estimate only splits ≥ conv3 fitted (results/b1_report_96k.md).
Head-only upper bound on these features (offline logistic regression): 0.67 balanced.

## Week 2 evaluation (2026-12-05)
**Accuracy after every taught gesture, per visitor, twist confusion** (`results/b1_week2_curves.md`,
`results/figs/b1_w2_curves.png`, `b1_w2_visitors.png`; `python week2_report_b1.py`, from `results/b1_runs.jsonl`):
- Without replay the network forgets: training everything drops balanced accuracy from 0.77 after the first taught
  gesture to 0.12 after the sixth (old gestures 0.05). Head-only training slows the drop (0.81 → 0.49).
- With replay the curve is flat after the second gesture: deployed `wide_qat` conv3 4-bit 0.79 → 0.73 → 0.72 →
  0.75 → 0.76 → 0.77; old gestures stay at 0.87–0.91 all the way.
- Spread over the 7 visitors (deployed): 0.766 ± 0.062, from 0.622 (J5) to 0.814 (M3). J5 is the hardest visitor
  in every configuration.
- Twists: with the deployed model twist_ccw is recognised 91 % of the time, twist_cw 58 %; 16 % of twist
  recordings get the other twist's label. Class-balanced replay raises twist_cw by about 6 points over uniform.

**On-board cost per configuration** (`results/b1_week2_device.md`, `python week2_device_table_b1.py`; visitor C1,
200 test recordings, lr 0.0003, firmware 355,856 B flash, log `results/b1_device_m5_20261205_184127.log`):
| split, bits | replay slots | trained params | train s / gesture | inference ms | balanced (board = host) |
|---|---|---|---|---|---|
| raw, 8-bit | 90 | 10,412 | 76.3 | 37.5 | 0.884 |
| conv3, 8-bit | 382 | 5,636 | 36.6 | 51.4 | 0.862 |
| conv3, 4-bit (default) | 749 | 5,636 | 37.1 | 51.4 | 0.847 |
| conv3, 2-bit | 1,465 | 5,636 | 37.1 | 51.4 | 0.817 |
| gap, 8-bit | 3,247 | 980 | 16.4 | 59.2 | 0.776 |
Every run: losses equal to the host's, 200/200 identical predictions, 15,360 B SRAM free (the learner always uses
the same static 175,104 B arena). The earlier C1 run (`b1_device_protocol_C1_s3_b4_20261205_125844.json`, balanced
0.776, twist mirror 0.56) used lr 0.001 by mistake; `device_protocol.py` now defaults to 0.0003.

**Live teaching demo on the Nano** (`results/b1_live_teach_demo_20261205.md`; `python live_demo.py --teach-only`,
run file `b1_live_demo_20261205_203232.json`):
- **New gestures work.** The board learned all 6 from 5 live examples each, in 36–37 s per gesture, and recognised
  them 14/18 times (78 %) right after teaching. Free SRAM stayed at 15,360 B.
- **The original 14 do not transfer to the Nano.** They scored 30 % live before teaching (earlier session,
  `b1_live_web_20261205_202132_progress.json`) and 0/10 after; most live movements got a newly taught label. On
  recorded visitors they stay at 0.87, so this is the Wii-to-Nano sensor gap, not replay forgetting.
- **Twists at the end** scored 1/6, with mirror confusion 1/6. They were done about twice as fast as when taught.
- **Two junk teaching examples:** 2 of 30 examples were short bumps (206 ms and 231 ms) captured as gestures.

**Fix after the demo (2026-12-05): teach the original gestures on the Nano, reject short examples.**
- Teaching examples under 400 ms are not kept (see Live segmentation).
- Teaching a gesture the model already knows now works as a re-teach (`b1_learner.c`, `b1_train_class`):
  - its output row moves halfway to the row imprinted from the 5 new examples, instead of staying Wii-trained;
  - its replay entries are replaced by the 5 new examples. Kept next to the 40 Wii entries, they would be the
    farthest from the class mean and the first to be evicted.
  - New classes are unchanged: the recorded C1 protocol gives the same 0.8467 balanced accuracy as before.
- `python live_demo.py --teach-only --teach-base --teach all` re-teaches the 10 original gestures first, then the 6 new
  ones.
- Board check, `python device_reteach_check.py` → `results/b1_device_reteach_20261205_210203.json`:
  - six new gestures (C1), then swipe_right, swipe_up and swipe_upleft re-taught with visitor C2's examples;
  - board and PC losses identical, replay entries of each re-taught gesture 40 → 5 on both;
  - 37.0–37.4 s per re-teach, 100/100 identical predictions, board balanced accuracy 0.807 on 100 recorded tests.
- **Live run with the originals re-taught** (`results/b1_live_reteach_demo_20261205.md`, run file
  `b1_live_demo_20261205_210409.json`):
  - originals right after re-teaching: 4/10;
  - originals after also teaching the six new gestures: 3/10, against 0/10 in the first demo;
  - new gestures right after teaching: 15/18;
  - twists at the end: 4/6 correct, against 1/6;
  - no junk teaching examples kept; the 400 ms rule caught one 255 ms bump.
  - The originals are still weak live. They were tested faster than taught (swipes 0.28–0.64 s), and the 4 diagonal
    swipes were not re-taught. Next: `--all-base`, and teach and test at the same pace.
- **Live run with all 14 originals re-taught and the 2 s teaching pause** (`results/b1_live_reteach14_demo_20261205.md`,
  run file `b1_live_demo_20261205_214054.json`):
  - new gestures 15/18 right after teaching; twists 6/6 at the end with no mirror confusion;
  - teaching examples now 2.9–7.4 s apart, so no return strokes were saved; swipe examples took 0.48–0.87 s;
  - originals still 3/14 right after re-teaching and 4/14 at the end; 6 of the 14 were called twist_ccw, the
    gesture taught last;
  - final losses 0.9–1.5: only the layers after conv3 learn, from 5 examples per gesture, with 100 replay entries.
  - Conclusion: live learning of new gestures works. The originals need feature layers trained on Nano data.

**Start-bias margin for new gestures (2026-12-05, `CFG ... margin=0.25`).**
- With imprint, a new gesture's bias started tied with the best old gesture at its own examples, so the gesture
  taught last won ambiguous inputs (6 of 14 originals in the last live run).
- `imprint_margin` m now starts it m × (best − mean old logit) lower. The C default stays 0, so all recorded results
  above are unchanged; the live demo sends `margin=0.25`.
- Sweep on the recorded visitors, `python margin_sweep_b1.py` → `results/b1_margin_sweep.md`:
  - the gesture taught last takes 2.6 % → 0.4 % of other gestures' test examples;
  - twist mirror confusion 0.159 → 0.074;
  - balanced accuracy unchanged, 0.766 → 0.767;
  - with all 14 originals re-taught first (like the live run): balanced 0.933 → 0.979, mirror 0.157 → 0;
  - margins of 0.5 and above cost taught-gesture accuracy.
- Board check: `python device_reteach_check.py --margin 0.25` → `results/b1_device_reteach_m0.25_20261205_223028.json`.
  Losses equal the PC's, 100/100 identical predictions, board balanced 0.814 (0.807 at margin 0).
- Not yet tested live.

## Fallbacks (from the brief) supported
- dense-only training on pooled latents = `CFG split=5`
- injected visitor recordings over serial instead of live IMU = `device_protocol.py` / `TEACHX`
- host-marked segmentation: stream raw IMU (`STREAM 1`) and inject (`X`) — report the substitution.

## Week 3 (2026-12-17): intensity normalisation, new base model, Nano recorder — host results
This section was written before the board runs and covers host results only. The firmware has carried
`wide_norm_qat` since later that day (`python use_model.py wide_norm_qat`); the board results are in the sections below.
Full tables: `results/b1_week3_report.md`; cause analysis: `results/b1_week3_gap.md`; runs: `results/b1_week3_runs.jsonl`.

**What was measured (from data already in the repo, `python week3_gap_b1.py`).**
- The 36 labelled live Nano attempts of 2026-12-05 (`results/b1_match_*.json`) were done at about a quarter of the
  6DMG intensity: median movement 0.24 g against 1.06 g, rotation 1.6 against 7.8 rad/s. In 12 of 36 the board's
  motion threshold found no movement.
- `wide_qat` on recorded visitors with the movement scaled down: 0.912 at 100 %, 0.863 at 50 %, 0.576 at 25 %,
  0.340 at 15 %. The live score of the originals (3–4 / 14) is in that range.
- The firmware's segmentation rule on 6DMG recordings costs nothing (0.912 → 0.908), and no other axis map fits the
  live data better (gyro: the board's map is the best of 48).
- Open: the live attempts also differ from 6DMG in shape (template correlation 0.08 / 0.21 against 0.76 / 0.73), and
  no model scores them (`wide_qat` 9/36, `wide_norm_qat` 8/36). Whether dataset-like gestures on the Nano are
  recognised has to be tested on the board.

**Change.** `b1_preprocess` (`b1_learner.c`) scales the movement of each gesture to a fixed intensity before the
z-score: acc about its mean over the gesture, gyro about zero, gain clamped to 1/8…8. The parameters travel in the
model blob (**blob version 2**; version 1 blobs give bit-identical results to before: checked on all 4,211
recordings and the 0.766 protocol run). Same plain CNN, 10,412 params, 102.7 k MACs, same SRAM plan.
- `python train_base_robust.py --name wide_norm_qat --p-amp 0 --amp-norm` → `models/wide_norm_qat`
  (base gestures int8, visitors: 0.928; at 25 % intensity 0.920). `--p-amp > 0` without `--amp-norm` is the
  discarded alternative (amplitude augmentation only): robust base model, but balanced accuracy 0.655 ± 0.037 over
  5 seeds against 0.734 ± 0.030 without it.
- C preprocessing against the numpy twin used in training: 100.00 % identical input codes, max 1 level.

**Results, host, 171 KB budget, 7 visitors (balanced / old / taught / twist mirror):**
| configuration | slots | balanced | old | taught | mirror |
|---|---|---|---|---|---|
| before: `wide_qat`, conv3, 4-bit (on the board now) | 749 | 0.766 ± 0.062 | 0.872 | 0.660 | 0.159 |
| `wide_norm_qat`, conv3, 4-bit | 749 | 0.796 ± 0.072 | 0.898 | 0.695 | 0.096 |
| `wide_norm_qat`, conv3, 4-bit, 120 steps | 749 | 0.821 ± 0.080 | 0.891 | 0.751 | 0.089 |
| `wide_norm_qat`, raw replay, 4-bit | 178 | **0.845 ± 0.066** | 0.903 | 0.786 | 0.037 |
| `pruned67_norm` (4,974 params, 49.7 k MACs), raw, 4-bit | 529 | 0.786 ± 0.072 | 0.894 | 0.678 | 0.068 |
- Raw 4-bit beats the week-2 default for all 7 visitors (+0.055 to +0.123); conv3 4-bit for 6 of 7 (mean +0.030,
  inside the visitor spread).
- Pre-training seed study, conv3 4-bit, 5 seeds each: 0.734 ± 0.030 without and 0.803 ± 0.022 with the
  normalisation (every seed with it is above every seed without). The seed alone moves the headline by ±0.03.
- Narrow in full against wide selective at the same budget: `pruned67_norm` trained in full 0.786, `wide_norm_qat`
  from conv3 0.796 (tie), `wide_norm_qat` in full 0.845. The pruned net cannot be trained selectively (conv3 0.546).
- Expected cost on the board from the week-2 table (same layer sizes): conv3 about 37 s per gesture, raw or
  120 steps about 75 s. To be measured.

**To put it on the board (not done):**
```
python use_model.py wide_norm_qat            # writes model_blob.h (python use_model.py wide_qat goes back, byte-identical)
# Arduino IDE: upload b1_gesture.ino
python device_check.py --model wide_norm_qat                                    # flash, SRAM, timing, agreement
python device_protocol.py --model wide_norm_qat --visitor C1 --split 0 --bits 4 # and --split 3 --bits 4
python nano_dataset.py record --person <name> --reps 5                          # labelled Nano recordings (prints your intensity)
python nano_dataset.py eval --model wide_qat wide_norm_qat                      # what each model answers on them
python live_demo.py --teach all
```
`device_check.py` / `device_protocol.py` inject already-preprocessed inputs, so they do not exercise the new
preprocessing on the board; the live run and `PROFILE` (preprocessing time) do.
`nano_dataset.py record` was tested without a board by replaying 14 dataset recordings through the inverse axis
map as a fake IMU stream: 14/14 found, 14/14 the same answer as on the original recording.
6DMG is also on GitHub: `olivesgatech/6DMG`, `6DMG_loader/6DMG_mat_061411.rar` → `matR/` (4,211 files used).

## 2026-12-17, on the board: new model checked, live recordings, axis map changed
- **`wide_norm_qat` on the Nano** (`results/b1_device_check_20261217_140003.json`): blob parses, 150/150 predictions equal
  to the host, max |Δlogit| 5e-5, accuracy 0.94 both; int8 inference 59.4 ms, preprocessing 1.28–1.30 ms (1.1 ms before
  the intensity normalisation), free SRAM 15,360 B, same learner plan (749 slots).
- **Serial on macOS:** the 780-character `X` / `TEACHX` lines lost characters with 64-byte chunks every 2 ms
  (`ERR unknown f01`). `b1_serial.py` now sends 32 bytes every 4 ms and re-sends a mangled line (up to 5 times).
- **42 labelled live recordings** (`data/nano/rafay_20261217_142807.npz`, 14 base gestures × 3, median movement 0.80 g =
  75 % of 6DMG, rotation 34 %, 1.37 s): `wide_qat` 9/42, `wide_norm_qat` 4/42
  (`results/b1_nano_eval_20261217_144259.md`). So at near-dataset intensity the originals still fail: **intensity was
  not the main cause**, and the intensity normalisation alone does not fix the live problem.
- **Cause found: the axis map does not match the hold.** The same recordings scored under all 24 orientations of the
  kit (`python nano_dataset.py holds`, `results/b1_nano_holds_rafay_20261217.md`): turned 90° left of the calibrated
  hold, `wide_norm_qat` gets 22/42 (pokes, V, X 17/18; swipes 5/24) and `wide_qat` 18/42; every other orientation
  ≤ 12/42. The 2026-12-05 attempts agree: 19/36 against 8/36 (`results/b1_nano_holds_match20261205.md`). The hold in
  these recordings (photo from the session): kit flat, chips up, USB plug toward the wrist, the Nano's antenna end
  pointing at the screen, as the motion guide says. In board axes the best map means +x forward, +y right, +z up, so
  the 4-pose calibration of 2026-11-21 must have been done with the kit a quarter turn from this hold.
- **Change:** `config.h` default map is now `AXIS 2 3 -1 3 2 1` (old hold: send `AXIS 1 3 2 3 1 -2`). Needs an upload.
  Not yet re-tested live. The swipes are still weak in these recordings (many had several movements and little
  wrist rotation); `nano_dataset.py record` now prints what the model answers after every recording.
- New model against old on 42 recordings under the right map: 22 against 18, too few to call a difference.

## 2026-12-17 (afternoon): recorder bug found, recordings re-cut — CORRECTS the numbers of the section above
- **Bug in `nano_dataset.py record` (mine, fixed):** the IMU stream stayed on while the script waited at a prompt, so
  each "3.5 s recording" also held everything since the previous one (file spans 6.7–131 s, median 13.5 s). The
  "longest movement" was often the hand returning, and the printed duration / intensity / "movements seen" were about
  that, not about the gesture. The numbers above (9/42, 4/42, 22/42, "swipes 5/24", "75 % intensity") came from those
  contaminated cuts. The stream is now switched on at GO and off after the window; old files are repaired when read
  (`read_file`: only the last 3.5 s of a recording, segmented again).
- **Re-cut, 42 recordings of 14:28 (`data/nano/rafay_20261217_142807.npz`), firmware preprocessing on the host:**
  one movement in 41 of 42 windows, median 0.90 s, movement 1.01 g (95 % of 6DMG), rotation 40 %.
  | axis map | `wide_qat` | `wide_norm_qat` |
  |---|---|---|
  | 2026-11-21 calibration `1 3 2 3 1 -2` (on the board until today) | 10/42 | 8/42 |
  | `2 3 -1 3 2 1` (new default) | 32/42 | **38/42** (swipes 20/24, pokes V X 18/18) |
  | best of the other 22 orientations | 16/42 | 22/42 |
  Files: `results/b1_nano_holds_rafay_20261217.md`, `results/b1_nano_eval_rafay_142807_recut_newaxis.md`.
  The 4 misses of `wide_norm_qat`: swipe_upleft 3× read as swipe_downleft, swipe_downleft 1× as poke_right.
- **15 recordings of 15:58 with the new map on the board** (5 swipe types × 3; several were repeated until the then
  still faulty feedback line said "right", so they are a selected set): 14/15 for both models
  (`results/b1_nano_eval_rafay_155823_recut.md`).
- **Conclusion:** the live failure of the 14 originals was the axis map. With the corrected map the recorded live
  gestures are recognised at 38/42 (new model) and 32/42 (old model); the map was chosen on the same 42 recordings
  (1 of 24 orientations). Still offline scoring of live recordings: the board's own live run (`live_demo.py`) is next.
- USB link dropped twice during recording (once not back within a minute); cause not established (cable, reset button,
  or the board blocking on the unread stream, which the fix above removes).

## 2026-12-17: `wide_norm_qat` protocol on the board (visitor C1, 200 test recordings, lr 0.0003)
| split, bits | replay slots | train s / gesture | inference ms | balanced, board = host | losses | file |
|---|---|---|---|---|---|---|
| conv3, 4-bit | 749 | 35.9–37.3 | 50.6 | 0.821 = 0.821, 200/200 identical predictions | equal to 4 decimals | `results/b1_device_protocol_C1_s3_b4_20261217_164836.json` |
| raw, 4-bit | 178 | 73.8–76.1 | 37.5 | 0.869 = 0.869, 200/200 identical predictions | equal to 4 decimals | `results/b1_device_protocol_C1_s0_b4_20261217_165648.json` |
- Same cost as `wide_qat` in the week-2 table (conv3 37.1 s, raw 76.3 s): the intensity normalisation adds no training time.
- On this one visitor and these 200 recordings `wide_qat` scored 0.847 (conv3, 4-bit) and 0.884 (raw, 8-bit) in week 2,
  so here the new model is 0.026 lower at conv3; over all 7 visitors on the host it is 0.030 higher (0.796 against
  0.766). One visitor is not enough to rank the two.
- The board lay still on the table for the 15 minutes of these runs and the USB link did not drop.

## 2026-12-17 (evening): labelled live run on the board, new model + new axis map
`python live_demo.py --teach all --all-base`, one person (not in 6DMG), `wide_norm_qat`, `AXIS 2 3 -1 3 2 1`, conv3 4-bit,
margin 0.25. Run file `results/b1_live_demo_20261217_172238.json` (+ `.log`).
| phase | today | week 2 run 1: same procedure, no re-teaching (`b1_live_teach_demo_20261205.md`) | week 2 run 3: all 14 originals re-taught on the Nano first (`b1_live_reteach14_demo_20261205.md`) |
|---|---|---|---|
| still, 15 s | 3 false triggers | – | – |
| originals before teaching the new ones | **18/28 (64 %)**, 1 missed, 0 extra | 6/20 (30 %), earlier session that day | 3/14 right after re-teaching |
| circles right after teaching (4 × 3) | 12/12 | 9/12 | 9/12 |
| twist_cw / twist_ccw right after teaching | 0/3 / 3/3 | 2/3 / 3/3 | 3/3 / 3/3 |
| new gestures right after teaching, total | 15/18 | 14/18 | 15/18 |
| originals after all six taught | **8/14 (57 %)** | 0/10 | 4/14 |
| twists at the end, alternating | 5/6, mirror confusion 0/6 | 1/6, mirror 1/6 | 6/6, 0/6 |
Week 2 used `wide_qat` with the old axis map, 10 of the 14 originals in run 1, and one try per gesture; today's
run is `wide_norm_qat` with the new map, a different person, all 14 originals. Run 1 is the like-for-like procedure.
- Training on the board 35.9–37.5 s per gesture; inference 50.6 ms; label 54.4 ms after the end of the gesture
  (+250 ms end detection); free SRAM 15,360 B, stack peak 6,648 B.
- Misses of the originals before teaching: 3 swipes read as the poke in the same direction (hand returned without a
  pause), 3 pokes read as a swipe (return too slow), swipe_down → swipe_up, swipe_upleft → swipe_up,
  swipe_downright → v_shape, one X too long (rejected). Second pass 10/14.
- twist_cw: teaching examples 618 / 1492 / 1450 / 1525 / 1682 ms (uneven), loss 0.85, 0/3 right after teaching; in the
  forgetting check 4 of the 6 misses were answered "twist_cw". Re-run with even twist examples before the demo.
- Two earlier runs of the same evening are not results: `..._170344` (board detected nothing: SEG was sent while the
  board was busy with CFG; `live_demo.py` now sends it afterwards and reads it back) and `..._171405` (10/28: the
  script gave 1.2 s to return and scored return strokes; now 2.5 s and everything before GO is discarded).

## 2026-12-17 (19:07): twist_cw re-taught on top of the six taught gestures (no reset)
`python teach_one.py --gesture twist_cw --keep --tests 5 --also twist_ccw swipe_right swipe_left`, same power-on
session as the live run above (board reported 20 known gestures). File `results/b1_teach_one_20261217_190754.json`.
- examples 1499 / 1697 / 1425 / 1836 / 1745 ms (even), training 37.4 s, loss 0.692;
- twist_cw 3/5 (misses: swipe_downleft, swipe_upright); twist_ccw 2/2;
- swipe_right 0/2 (twist_ccw, not detected), swipe_left 0/2 (not detected, circle_ver_cw): after seven teachings in a
  row the two swipes tested were lost. Four attempts only; two of the misses were "not detected" (the script discards
  anything that moves before GO).
- A separate run from the live demo: its numbers do not replace the 0/3 and 15/18 of that run.
