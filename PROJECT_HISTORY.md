# AI624 Track B: project history and handoff

**Purpose of this file:** everything a teammate (or a teammate's Claude) needs to continue the project from where it
stands on **2026-12-12** (after the Week 2 progress presentation): what was built, every decision and why, all measured results, what broke and how it
was fixed, how to run things, and what is left. The two detailed run guides are
[`B1_teach_a_gesture/README_B1.md`](B1_teach_a_gesture/README_B1.md) and
[`B2_learned_compression/README_B2.md`](B2_learned_compression/README_B2.md); this file is the story and the map.

Course: LUMS AI624 "AI on Edge Devices", Fall 2026, **Track B** = mandatory **B1 Teach-a-Gesture** (on-device
continual learning under 256 KB SRAM) + **B2 Adaptive-bitrate learned image compression** (camera to BLE).
Group number: unknown at the time of writing (placeholder `AI624-GXX`).

**Deadlines:** progress presentations 2026-11-29 and 2026-12-06 · final demo / viva 2026-12-20 · code + report 2026-12-24.

---

## 0. Start here: handoff for the final week (state on 2026-12-12)

Weeks 1 and 2 are done and presented. What is left is the **final week**: final demo / viva on 2026-12-20,
code + final report on 2026-12-24. All code, results, slides and reports up to now are in this repo.

**Week 2 material (read these first, they are short):**
- `Week2_in_brief_B1_B2.pdf` (repo root, 4 pages): what each Week 2 milestone asked for and how we met it.
- `Week2_milestones_at_a_glance_B1_B2.pdf`: one-page summary.
- B1: `B1_teach_a_gesture/presentation_week2/` – `B1_week2_slides.pdf`, `B1_week2_report.pdf` (14 pages),
  `slides.html` + `make_charts.py` (the slide source; re-run `make_charts.py` to rebuild the SVG charts).
- B2: `B2_learned_compression/presentation_week2/` – `B2_week2_slides.pdf`, `B2_week2_report.pdf`, `slides.html`,
  `make_charts.py`. Week 1 B2 material: `B2_learned_compression/presentation_week1/` and `Presentation_1_B2/`.
- 3D gesture guide: open `B1_teach_a_gesture/motion_guide/B1_motion_guide_3d.html` in a browser (or
  `python -m http.server 8765 --directory B1_teach_a_gesture/hold_guide` for the board-holding guide).

**B1 – what is left for the final week** (from the Week 3 plan slide):
1. **Close the sensor gap (most important).** The 14 original gestures reach only 3–4 / 14 live, because the
   frozen conv1–3 layers were trained on 6DMG Wii-remote data, not on the Nano's IMU. Teaching new gestures
   works (15/18 live, twists 6/6). Plan:
   - Record our own Nano dataset. The firmware already streams raw IMU samples: serial command `STREAM 1`
     prints `I <micros> ax ay az gx gy gz` (board frame, before the axis map). A recording script
     (e.g. `python/record_dataset.py` on top of `b1_serial.py`) still has to be written: prompt a gesture,
     record it, cut it with the same segmentation as the firmware (`config.h`), apply the axis map
     `AXIS 1 3 2 3 1 -2`, gyro bias and units exactly like `imu_tick` in `b1_gesture.ino`, save with the label.
   - Target: 14 originals (ideally all 20), 10–20 repetitions each, 2–3 people; keep one person for testing.
   - Recompute the normalisation mean/std with Nano data (quick win), then fine-tune / retrain the base model on
     6DMG + Nano data (`train_base.py`), QAT, export (`export_b1.py`), flash, and re-run `live_demo.py --teach all`.
   - Also possible: more augmentation (rotation, scale, noise, speed); up to 8 teaching examples (`B1_MAX_NEW`).
   - Demo fallback: stream recorded visitor sequences for the originals.
2. **Live test of margin 0.25** (on the board and checked offline, not yet run live).
3. **Faster int8 conv** (37 cycles/MAC now; the B2 im2col + SIMD kernel reached 6–12): optional.
4. **Further compression**: the pruned model (−52 %, 4,974 params) still needs its inference time on the board.
5. **Final evaluation table** with teaching time and latency by stage; final README clean-up and report.

**B2 – what is left for the final week:**
1. ~~Harden the full pipeline: clean disconnect and auto-recovery after a dropped BLE link.~~ Done 2026-12-13:
   forced drop + adaptive host-silence watchdog on the board, heartbeat + 15 s command timeout on the host (section 4.4,
   item 6). Full BLE sweep and a 24-cycle stress run pass. Disconnect Bluetooth audio before demos (it caused 3 %
   notification loss).
2. ~~Re-record the three live demos in one session with logs (Demo 1 budget, Demo 2 progressive k, Demo 3
   decoders D1–D4). Re-test the budget demo with `--fps-target 0.3`.~~ Done 2026-12-13 (README_B2, "Live demos
   over BLE"): 30 frames in 110 s, no drop; k = ⌊bw / 0.3 / 248⌋ exactly from 250 to ≥1,483 B/s.
3. ~~Faster encoding (2.5 s bench / 3.07 s live): faster depthwise kernel or pause BLE during encode (1.8 s without).~~
   2026-12-13: new encoder p4 (3.65 M MACs, trained on Colab), deployed: encode 0.74 s (4×), 0.57 fps over BLE,
   equal quality at k=3–6, −0.4 dB at k=16 (README_B2 "Fast encoder p4").
   2026-12-14: p8 (3.04 M MACs) and s222_lite also trained to the end; p8 deployed: encode 0.57–0.64 s (5.1× s222),
   equal to p4 from k=3, +0.85 dB at k=1 (README_B2 "Fast encoders p4 / p8").
   2026-12-14: 12-channel cap + overlapped BLE sending + expanded-weight kernel (encode 0.42 s, bit-exact):
   BLE ~0.55 → ~1.05 fps (README_B2 "Frame rate"). Link drops ~every 1–2 min at that rate, auto-recovering.
   2026-12-14 (late): **s222 flashed back as the main codec** (PDF: one fixed, strongest encoder for Tasks 6–8 and
   Demo 3; p4/p8 = encoder exploration). Layer 0 padded 75→76 onto the new kernel: s222 encode 2.5–2.9 → 2.0 s,
   bit-exact, 0.36 fps over BLE (README_B2 "s222 back as the main codec"). p8 build kept for a fast-mode demo.
   Encode-time spread (1 in 6 runs 1.4–1.8 s) investigated: not interrupts, data, cache misses or flash vs RAM;
   output identical; unresolved hardware effect. Added a 30 s hardware watchdog.
   Two-encoder firmware: s222 (ENC 0, default) + p8 (ENC 1) in one build, switched live from the viewer (key E);
   both bit-exact on the board; RAM unchanged (README_B2 "Two encoders in one firmware"). Open: BLE link drops ~1 per 100–300 s
   (board auto-resets, viewer reconnects; README_B2 BLE item 7).
4. Channels 12–16 add < 0.01 dB but 31 % of the bytes: re-weight later channels or cap at 11.
5. Final quality + device tables for the deployed model; README and report.
6. Points the Week 2 B2 slides did not cover well and the final report should: the full JPEG comparison,
   why 5 bits, the BLE reliability fixes (section 4.4), and Demo 3.

**Final report:** not started (due 2026-12-24). Reuse the Week 2 reports, `b1_report.md`, `b2_report.md`,
`results/b1_week2_*.md`, `results/b2_week2_full_eval.md` and the figures in `results/figs/`.

---

## 1. Status at a glance

| Part | State |
|---|---|
| B1 base model (6DMG, int8) | Done. 14 base gestures, int8 QAT model `wide_qat`, 94 % visitor accuracy on the board |
| B1 on-device learner (own C engine) | Done. Latent replay at conv3, 4-bit buffer, 171 KB budget; host == device bit-for-bit |
| B1 experiments (Tasks 2-4) | Done on the host (firmware code compiled for the PC). Report: `B1_teach_a_gesture/results/b1_report.md` |
| B1 on-board protocol | Done. Visitor C1 taught 6 gestures on the board: identical losses and 100 % agreement with the host |
| B1 IMU axis calibration | Done 2026-11-21 (4-pose method); gyro bias now subtracted |
| B1 live teach demo | Done once (twist_cw taught live in 36.6 s). **No labelled live accuracy yet**, see section 6 |
| B2 codec training (Kaggle T4) | Done. Encoder `s222`, decoders D1-D4 + Swin, QAT at 4/5/6 bits |
| B2 deployed encoder | `qat_s222_D3_b5` (5-bit, 16 channels; streams k≤12); board == PC bit-exact; encode 2.0 s, 0.36 fps BLE |
| B2 BLE link | Working, 7.9 KB/s lossless after 5 firmware fixes (section 4.4) |
| B2 live demos 1-3 | Done over BLE (images in `B2_learned_compression/results/`) |
| Written report + slides | Week 2 done (2026-12-05): `B1_teach_a_gesture/presentation_week2/B1_week2_slides.pdf` + `B1_week2_report.pdf`; `B2_learned_compression/presentation_week2/B2_week2_slides.pdf` + `B2_week2_report.pdf`. Final report (due 2026-12-24) not started |

---

## 2. Hardware, toolchain, repo layout

- **Board:** original Arduino Nano 33 BLE Sense (LSM9DS1 IMU, nRF52840, 256 KB SRAM, 1 MB flash) + Harvard TinyML
  shield + OV7675 camera. On the original PC it enumerates as **COM4**.
- **Arduino:** Arduino IDE 2 (its bundled `arduino-cli`), core *Arduino Mbed OS Nano Boards 4.6.0*
  (FQBN `arduino:mbed_nano:nano33ble`), libraries *Harvard_TinyMLx*, *Arduino_LSM9DS1*, *ArduinoBLE 2.1.0*.
  On Windows the CLI lives at
  `C:\Program Files\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe`.
  The first compile that includes ArduinoBLE takes more than 10 minutes.
- **Python 3.12:** `pip install torch torchvision numpy scipy matplotlib pillow pyserial bleak pygame ziglang lpips pytorch-msssim kaggle`
- **Heavy training:** Kaggle notebooks with a T4 GPU (the original PC has no GPU).

```
common/nanoml/          shared C99 kernels (int8 inference + float training) - the canonical copy
tools/sync_engine.py    copies common/nanoml into each sketch (Arduino only compiles files inside the sketch)
B1_teach_a_gesture/     firmware/b1_gesture, python/, models/, results/, README_B1.md
B2_learned_compression/ firmware/b2_encoder, python/, kaggle/, runs/ (trained checkpoints), results/, README_B2.md
data/                   NOT in git - see section 7
PROJECT_HISTORY.md      this file      CLAUDE.md   instructions for Claude Code sessions
```

**Key design choice for both projects:** the *same C source files* run on the Nano and are compiled into a Windows
DLL with `python -m ziglang cc -shared` and driven from Python via ctypes (`b1sim.py`, `b2c.py`). Host sweeps
therefore use the device's own arithmetic, and the device checks compare host and board outputs directly.
Floating-point contraction is disabled (`fp-contract=off`) so results are bit-identical.

---

## 3. B1: Teach-a-Gesture

### 3.1 Decisions
- **Own C/C++ training engine instead of AIfES**, so the same code runs on the board and on the PC
  (host/device agreement, fast host sweeps).
- **Dataset 6DMG**, right-handed users only. 21 users: 14 pre-train users, 7 "visitors" = every third user sorted
  (C1 J1 J5 M3 S2 U1 Y3); validation users B2, T2. 14 base gestures (swipes, pokes, V, X); taught later in this
  order: circle_hor_cw, circle_hor_ccw, circle_ver_cw, circle_ver_ccw, twist_cw, twist_ccw (ids 14-19).
  5 teaching examples per gesture (lowest trial numbers). Channels: acc xyz (g) + gyro yaw/pitch/roll (rad/s),
  resampled to 64 steps, per-channel z-score.
- **Model "wide":** plain 1-D CNN 16-24-32-48 channels, kernels 5/5/3/3, strides 2/2/2/1, BN folded, GAP, dense 20.
  10,412 params, 102.7 k MACs. Int8: per-channel symmetric weights, per-tensor asymmetric activations.
  Deployed variant **`wide_qat`** (30 QAT epochs). Also built: `pruned67` (L1 channel pruning + QAT).
- **Learner:** frozen int8 prefix + float32 trainable suffix, SGD + momentum, replay buffer at 32/8/4/2 bits,
  class-balanced draws, herding-selected exemplars stored in flash, weight imprinting for new head rows,
  bump-allocated arena sized to a fixed SRAM budget. Splits: 0 raw input, 1-4 after conv i, 5 after GAP.
- **Learning budget measured on the board:** learner compiled out → `free_now` 191,488 B; minus a 16 KB margin
  → **175,104 B (171 KB)**, fixed in `config.h` and used for every host sweep.

### 3.2 Results (host = firmware learner compiled for the PC, 171 KB, 7 visitors; balanced accuracy)
| Config | Balanced | Note |
|---|---|---|
| No replay, train everything | 0.118 | catastrophic forgetting |
| No replay, head only | 0.486 | |
| Raw replay, float32 | 0.758 | full-network training needs 140 KB |
| Raw replay, int8 / 4-bit | 0.772 / 0.773 | |
| Latent replay @conv3, float32 | 0.684 | |
| Pruned67 + QAT, full training, int8 raw replay | 0.713 | |
| **wide_qat, latent @conv3, 4-bit, 749 slots (firmware default)** | **0.766** | old 0.872, taught 0.660 |
Head-only upper bound on these features (offline logistic regression): 0.67. Full tables:
`B1_teach_a_gesture/results/b1_report.md` (and `b1_report_96k.md` for the earlier 96 KB budget).

### 3.3 On-board measurements
- Learner-on build: flash 355 KB, static RAM 241,008 B, free 15,360 B, stack peak 5.3 KB.
- Int8 inference 58.7 ms (about 37 cycles/MAC); preprocessing 1.1 ms.
- 150 visitor samples: **100 % identical predictions host vs board**, max |Δlogit| 5e-5, accuracy 94 %.
- Full protocol on the board (visitor C1, split 3, 4-bit): 36-37 s per taught gesture, losses identical to the
  host to 4 decimals, 100 % prediction agreement, balanced 0.776 (that run used lr 0.001 by mistake).
- 2026-12-05, lr 0.0003, visitor C1: raw 8-bit 76 s/gesture, balanced 0.884; conv3 8/4/2-bit 37 s, 0.862 / 0.847 /
  0.817; gap 8-bit 16 s, 0.776; all 100 % equal to the host (`B1_teach_a_gesture/results/b1_week2_device.md`).

### 3.4 IMU axis calibration (2026-11-21)
The firmware maps the LSM9DS1 axes into the 6DMG (Wii remote) convention. The placeholder map was wrong.
- First attempt `calibrate_axes.py` (correlate 4 performed gestures with 6DMG templates): **inconclusive**,
  best candidates tied at 0.097 / 0.094 / 0.092.
- Working method `calibrate_axes_static.py`: 4 held poses (flat, nose up, twist clockwise, turn right), each
  checked immediately. 6DMG convention read off the data: gravity on +ay at rest, nose-up moves it to -az, a
  clockwise twist moves it to -ax; turning right gives negative yaw.
  Result: board +z = up, -y = front, +x = right → **`AXIS 1 3 2 3 1 -2`** (now the default in `config.h`).
  Gyro zero-rate offset 9.8 / 12.8 / 2.6 °/s (board x/y/z) is now subtracted (`GYRO_BIAS_DPS`, run-time `GBIAS`).

### 3.5 Live teach demo (2026-11-21, `results/b1_live_20261121_182236.log`)
- twist_cw taught live: 5 examples, on-board training 36.6 s, loss 0.19. twist_cw was never predicted before
  teaching and was the most frequent detection after it (84 of 162).
- Latency: inference 51 ms; label 56 ms after the end of the gesture is detected (+ ~126 ms end detection).
- Caveats: median confidence only 0.36; returning the wrist after a twist is segmented as a separate gesture
  (often labelled swipe_down), and one of the 5 teaching examples was very likely that return motion.

---

## 4. B2: adaptive-bitrate learned compression

### 4.1 Design
Camera QCIF 176×144 RGB565 → **int8 encoder on the Nano, row-streamed** (each layer keeps only k rows in a ring:
10.7 KB instead of ~184 KB of feature maps) → N = 16 ordered latent channels at 5 bits (18×22 each) → the first k
channels over BLE → PyTorch decoder on the PC. Ordered channels come from **tail-drop training** (random prefix k
per sample), so the sender never re-encodes; it just sends fewer channels when the budget drops.
Latent quantisation: sigmoid squash then b-bit straight-through rounding; on the board that is a 256-entry
int8→code lookup table (`B2_CODE_LUT`).

### 4.2 Training on Kaggle (`B2_learned_compression/kaggle/build_kernel.py`)
Datasets: DIV2K train HR for training, Kodak24 **evaluation only**. Kernels `usamaazam9/ai624-b2-stage1` and
`-stage2` (owned by the original author's Kaggle account; teammates should push copies under their own account
with `--user <their_kaggle_name>`).
- **Stage 1** (encoder exploration with decoder D2, 15k steps). Kodak PSNR (dB):

  | encoder | k=1 | k=3 | k=6 | k=N | MACs |
  |---|---|---|---|---|---|
  | mcucoder (baseline) | 20.15 | 23.73 | 24.43 | 24.52 | 18.1 M |
  | mcu_n16 | 20.21 | 23.70 | 24.32 | 24.41 | 18.4 M |
  | **s222 (chosen)** | 20.21 | 24.04 | 24.97 | 25.06 | 16.0 M |
  | s222_dw | 20.17 | 24.32 | 24.73 | 24.88 | 9.7 M |
  | mcu_s16_n48 | 19.21 | 21.78 | 22.65 | 23.47 | 18.1 M |
  | mcu_gdn (not int8-deployable) | 20.24 | 23.74 | 24.40 | 24.63 | 19.8 M |
- **Stage 2:** decoder ablation D1-D4 (s222 trained jointly with each, 20k steps): k=16 PSNR 24.23 / 25.67 /
  26.66 / 26.43 dB. Final s222+D3 (60k steps): 19.64 / 25.15 / 26.77 / 27.97 dB at k = 1/3/6/16. Swin
  transformer decoder on the frozen latent: 27.68 dB (worse than the CNN with 2.7× the parameters).
  QAT at full k: 4-bit 27.28 dB, **5-bit 27.90 dB (deployed)**, 6-bit 28.05 dB; at equal bitrate 4-bit wins below
  0.3 bpp, 5-bit from 0.5-1.0 bpp.
- JPEG reference: q5 0.221 bpp / 23.85 dB, q10 0.327 bpp / 26.67 dB, q50 0.906 bpp / 32.17 dB. The learned codec only
  wins at the lowest rates (k=3, 0.234 bpp: 25.06 dB); its ceiling is about 28 dB.
- Firmware int8 encoder vs float model: identical within 0.01 dB after QAT (PTQ lost 0.02-0.18 dB).

### 4.3 On-board measurements
- Flash 367 KB, static RAM 152 KB, BLE heap peak 32 KB, **free 76.8 KB**.
- Encode 3.13-3.17 s per frame (12.6 cycles/MAC, im2col + SMLAD kernel at -O3); reference kernel 5.94 s.
  With ArduinoBLE compiled out the same kernel needs 1.8 s: the BLE stack costs about half the CPU.
- Naive whole-map encoder (`B2_STREAMING 0`) does not link: 58,992 B over the RAM limit (the memory-wall result).
- **Host/device agreement:** `BOTH` command, 3 live frames, 6,336/6,336 codes identical each.
- USB serial 55.7-67 KB/s; **BLE 7.9 KB/s lossless** (ATT MTU 247, 30 ms pacing). Frame rate about 0.28 fps,
  limited by encoding.
- Rate control over BLE: budget 500/1000/1500/2000/3000/4000 B/s → k = 2/4/6/8/12/16, every frame complete.

### 4.4 BLE problems found and fixed (all in `firmware/b2_encoder`)
1. ArduinoBLE `writeValue()` reports success but drops a notification written before the previous one went out
   (unpaced: 50 % loss). Fix: pacing gap `B2_BLE_GAP_US 30000` (sweep: 15 ms 9.6 %, 25 ms 1.3 %, 30 ms 0 %), run-time `GAP`.
2. Commands lost when two arrived close together or during an encode. Fix: every control write is queued from
   a `BLEWritten` event handler.
3. Firmware froze when the link dropped mid-send: `HCIClass::sendAclPkt()` waits forever on `_pendingPkt`.
   Fix: `ble_fix.cpp` reads/resets that private counter (installed library untouched).
4. `OV767X_TinyMLx::readFrame()` disables interrupts for ~250 ms; the firmware now drains BLE before capturing.
5. The board did not re-advertise after a disconnect, and the radio sometimes kept a stale connection. Fix:
   re-advertise from `loop()`, drop stale handles, `DISC` command; the viewer reconnects automatically,
   retries scans 3×, and sends `DISC` over USB if the board cannot be found.
6. (2026-12-13) The board stayed "connected" to a host script that had exited: a command sent during encode waited
   up to 3.6 s against a 5 s host timeout; Windows keeps the link of a process that exits without disconnecting;
   and ArduinoBLE never forgets a dead peer, so `DISC` could not recover. Fix: `ble_fix_force_drop()` + a
   host-silence watchdog on the board (8 s + the board's own longest busy stretch: ~8 s idle, ~11.5 s streaming,
   ~17 s with `KERNEL ref`), a 3 s heartbeat and a 15 s command timeout in `b2_link.BleLink`.
   Details and tests in README_B2.

### 4.5 Live demos (viewer `python/b2_viewer.py --link ble`)
1. Budget control (UP/DOWN): `results/b2_live_*.csv`. The viewer's `--fps-target` now defaults to the real
   0.3 fps, so 608 B/s gives k = 8 (it used to give k = 1); **not yet re-tested live after that change**.
2. Progressive channels of one frame (P): `results/b2_progressive_170118.png`.
3. Decoder capacity D1-D4 on one raw frame (R): `results/b2_decoder_capacity_174735.png` (best image) and `_175642.png`.

### 4.6 Training failures (documented negative results)
- Stage 1 v1: a straight-through *clamp* on the latent collapsed to ~12 dB (latents saturated, 1 bit per channel).
  Fixed with the sigmoid squash. Kept in `runs/stage1_collapsed_clampSTE/` (logs only).
- Stage 2 v1: fp16 autocast overflowed at peak lr 5e-4; D4 and the 60k-step final run got NaN weights, which also
  poisoned the Swin and QAT runs. Fixed with a divergence guard in `b2_train.train` (skip non-finite steps,
  snapshot every 500 steps, roll back and halve lr). Kept in `runs/stage2_v1_fp16_nan/`.

---

## 5. How to run (short version; full guides in the READMEs)

```bash
# both firmwares: Arduino IDE -> open the .ino -> board "Arduino Nano 33 BLE" -> Upload
# (or arduino-cli compile/upload --fqbn arduino:mbed_nano:nano33ble)
cd B1_teach_a_gesture/python
python device_check.py                       # B1 device numbers + host/device agreement
python calibrate_axes_static.py --apply      # IMU axis map (already done; redo on a different board)
python teach_console.py                      # live demo: 'teach twist_cw', perform 5x, then test
python experiments.py                        # all host sweeps (~35 min) -> results/b1_report.md

cd ../../B2_learned_compression/python
python b2_device_check.py                    # PROFILE, MEM, bit-exact agreement on live frames
python measure_link.py --link ble tput --ms 10000
python measure_link.py --link ble sweep --budgets 4000 3000 2000 1500 1000 500
python b2_viewer.py --ckpt ../runs/stage2/b2_out/qat_s222_D3_b5/model.pt --link ble --decab-dir ../runs/stage2/b2_out
python report_b2.py --runs ../runs           # tables + RD plots -> results/b2_report.md
```
Only one program can own the board's serial port: close the Arduino Serial Monitor before running a script.
The board can carry only one firmware at a time (B1 or B2); upload the one you need.

---

## 6. What is left (suggested order)

1. **B1 labelled live test.** `python live_demo.py --teach all` prompts every gesture, scores misses, false triggers,
   live accuracy, teaching, forgetting and the twist pair. Do the gestures as in `motion_guide/B1_motion_guide_3d.html`:
   big and fast, and each twist turns AND returns in one flick (the 6DMG twists include the return).
   Done 2026-12-05 for Week 2: per-gesture curves, per-visitor spread and twist confusion (`results/b1_week2_curves.md`),
   on-board cost of 5 configurations (`results/b1_week2_device.md`), segmentation in milliseconds (README_B1).
   Live teaching demo done 2026-12-05 (`B1_teach_a_gesture/results/b1_live_teach_demo_20261205.md`):
   - taught gestures 14/18 right after teaching, 36–37 s training each;
   - original gestures 30 % live before teaching and 0/10 after (sensor gap: Wii-remote training data vs the Nano).
   Fix added 2026-12-05:
   - teaching examples under 400 ms are rejected;
   - teaching an original gesture again replaces its Wii replay entries with the Nano examples, and moves its head
     row halfway to the imprinted row;
   - board and PC agree: `results/b1_device_reteach_20261205_210203.json`, 100/100 identical predictions.
   Live run with the originals re-taught, 2026-12-05 (`B1_teach_a_gesture/results/b1_live_reteach_demo_20261205.md`):
   - originals 4/10 right after re-teaching and 3/10 after the six new gestures (was 0/10);
   - new gestures 15/18; twists at the end 4/6 (was 1/6); no junk teaching examples kept.
   Teaching pause added: after each teaching example the board ignores movement for 2 s, so the return to the
   start is not saved as an example (`SEG_TEACH_GAP_MS`).
   Live run with all 14 originals re-taught, 2026-12-05 (`B1_teach_a_gesture/results/b1_live_reteach14_demo_20261205.md`):
   - new gestures 15/18; twists 6/6 with 0/6 mirror confusion; teaching examples 2.9–7.4 s apart;
   - originals still 3/14 → 4/14; the last-taught gesture (twist_ccw) took 6 of the 14 answers.
   For the report: live teaching of new gestures works; the originals stay limited by the Wii-trained conv1–3.
   Start-bias margin added (`margin=0.25`, C default 0): a new gesture's bias starts below the best old gesture
   instead of tied with it. On recorded visitors (`B1_teach_a_gesture/results/b1_margin_sweep.md`):
   - the last-taught gesture's grab falls from 2.6 % to 0.4 %; twist mirror confusion 0.159 → 0.074;
   - balanced accuracy is unchanged (0.767); with all 14 re-taught first it rises 0.933 → 0.979.
   - Board and PC agree (`b1_device_reteach_m0.25_20261205_223028.json`). Not yet tested live.
   Options not done: up to 8 examples per gesture (`B1_MAX_NEW`); fine-tuning the full model on a few PC-recorded
   Nano sessions.
2. **Re-test the B2 budget demo** with the new `--fps-target 0.3` default.
3. **Report and slides** (progress talks on 2026-11-29 and 2026-12-06). The material is in both READMEs,
   `b1_report.md`, `b2_report.md`, `results/figs/` and the demo images.
4. Optional improvements: speed up the B1 int8 1-D conv (37 cycles/MAC) with the B2 im2col + SMLAD approach;
   investigate the low live confidence in B1 (sensor domain gap between the Nano and the Wii remote; maybe
   fine-tune on a few recordings from the Nano).

---

## 7. Data (not in this repo; download before running training or host sweeps)

| Data | Where to put it | Source |
|---|---|---|
| 6DMG (right-handed `.mat` files) | `data/raw/Motion Gesture/mat/matR/*.mat` | Zenodo record 10471794 (motion_gesture.zip, extract the rar archives) |
| Kodak24 | `data/kodak/images/train/kodim01.png ... kodim24.png` | Kaggle dataset `drxinchengzhu/kodak24` |
| DIV2K calibration images | `data/div2k_calib/0011.png, 0022.png, ..., 0088.png` (8 images) | Kaggle dataset `soumikrakshit/div2k-high-resolution-images` (DIV2K_train_HR) |
`python data6dmg.py` rebuilds the caches in `data/processed/`. The Kaggle training kernels attach DIV2K and Kodak
themselves. Without `data/`, everything that runs on the board (firmware, device checks, viewer, demos) still works.

---

## 8. Gotchas learned the hard way
- Do not edit `common/nanoml` while a B1 sweep runs: the sweep rebuilds a DLL that is in use and crashes.
  `tools/sync_engine.py` copies only files that changed.
- The first `INFO` right after an upload often times out while the board reboots; just retry.
- Windows can keep holding a BLE connection after a program is killed; the board then is not found. Send `DISC`
  over USB (the viewer does this automatically) or re-upload the firmware.
- A Python script killed while it opens a COM port can wedge the Windows serial driver; unplug and replug USB.
- Interactive scripts (`calibrate_*`, `teach_console.py`) need keyboard input: run them in a real terminal.
- Kaggle CLI prints a version warning on stderr, so the exit code is 1 even when a download succeeded.

---

## 9. Week 3 addendum (2026-12-17): B1 host work

Written before that day's board runs. Later on 2026-12-17 the board runs showed that the axis map *was* the main
cause of the live failure (a quarter turn off), which reverses the conclusion in the first bullet below. The
firmware now carries `wide_norm_qat` and `AXIS 2 3 -1 3 2 1`; see `B1_teach_a_gesture/README_B1.md`, sections from
"2026-12-17, on the board".

Details and commands: `B1_teach_a_gesture/README_B1.md`, last section. Reports: `B1_teach_a_gesture/results/b1_week3_gap.md`,
`b1_week3_report.md`.
- **Cause of the live failure of the originals, measured:** the labelled live attempts were done at about 23 % of the
  6DMG intensity; `wide_qat` falls from 0.91 to 0.58 on recorded visitors scaled to 25 %. Segmentation and the axis map
  were checked and are not the cause. The live attempts also differ in shape, so this is not yet proven on the sensor.
- **Fix (host):** per-gesture intensity normalisation in `b1_preprocess` (blob version 2, version 1 unchanged bit for
  bit) + new base model `wide_norm_qat`. Balanced 0.766 → 0.796 (conv3, 4-bit), 0.845 with raw 4-bit replay; base
  gestures stay at 0.92 down to 25 % intensity. Pruned variant `pruned67_norm`.
- **New tools:** `train_base_robust.py`, `week3_b1.py`, `week3_report_b1.py`, `week3_gap_b1.py`,
  `nano_dataset.py` (record / eval labelled Nano gestures; the recorder section 0 asked for), `use_model.py`.
- **Firmware:** `b1_learner.c/.h` changed (backward compatible); `model_blob.h` NOT changed. Not compiled for the
  Nano yet (host build and a gcc syntax check only).
- **Left:** flash `wide_norm_qat`, device checks, labelled live run at dataset intensity, board timings for the final
  table, B2 items in section 0, final report.
