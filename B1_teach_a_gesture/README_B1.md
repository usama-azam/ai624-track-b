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
   `Sketch uses ~355 KB … Global variables use ~164 KB` (96 KB of that is the learning arena).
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
python experiments.py --budget 98304     # all host sweeps (~35 min), then results/b1_report.md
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

Not yet done on the device (needs a person): the live `teach_console.py` demo. Optimisation opportunity for the lineage: the int8 1-D conv is
plain C at -Os (37 cycles/MAC); the B2 im2col + SMLAD kernel reached 6–12 cycles/MAC.

## Serial protocol (115200 baud, newline-terminated)
`PING · INFO · MEM · PROFILE · RESET · CFG split=3 bits=4 policy=2 evict=1 steps=60 lr=0.0003 bnew=4 brep=12 aug=1 imprint=1 seed=1234 cap=0`
`TEACH <cls>` (live, 5 repetitions) · `CANCEL` · `LIVE 0|1` · `STREAM 0|1` (raw IMU) · `SEG on off oncnt offcnt` ·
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

## Fallbacks (from the brief) supported
- dense-only training on pooled latents = `CFG split=5`
- injected visitor recordings over serial instead of live IMU = `device_protocol.py` / `TEACHX`
- host-marked segmentation: stream raw IMU (`STREAM 1`) and inject (`X`) — report the substitution.
