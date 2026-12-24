# AI624 Track B — B1 (Teach-a-Gesture) + B2 (Adaptive-bitrate learned compression)

**New here? Start with [`PROJECT_HISTORY.md`](PROJECT_HISTORY.md)**: status, all results, decisions, fixes and
the remaining work. The datasets in `data/` are not in the repo; section 7 of that file says how to get them.

Board: **original Arduino Nano 33 BLE Sense** (LSM9DS1) + TinyML shield + OV7675 camera.
Toolchain verified on this PC: Arduino IDE 2 (bundled arduino-cli 1.4.x), **Arduino Mbed OS Nano Boards 4.6.0**,
Harvard_TinyMLx 1.2.4-Alpha, Arduino_LSM9DS1 1.1.1, ArduinoBLE 2.1.0, Python 3.12, PyTorch 2.15 (2.12 or newer works).
Full list of versions, build flags and settings: [below](#versions-build-flags-and-settings).

```
common/nanoml/             shared int8 inference + float training kernels (C99) — canonical copy
tools/sync_engine.py       copies common/nanoml into each sketch (Arduino only compiles inside the sketch)
B1_teach_a_gesture/        README_B1.md  — firmware, python (training, host simulator, device tools), results
B2_learned_compression/    README_B2.md  — firmware, python (codec, Kaggle training, viewer), results
data/                      6DMG (raw), Kodak24, a few DIV2K images for int8 calibration (not in git)
```

Key design choice (both projects): the **same C source files** run on the Nano and are compiled into a
Windows DLL with `zig cc` (`pip install ziglang`), which Python drives with ctypes. Every host sweep therefore
uses the device's own arithmetic, and the device spot-checks (`device_check.py`, `device_protocol.py`,
B2 `b2c.py`) compare host and board predictions directly.

**Running the B2 live demo: [`B2_learned_compression/DEMO_B2.md`](B2_learned_compression/DEMO_B2.md)** (setup, flashing,
viewer keys, demo script, troubleshooting).

The final report (NeurIPS 2026 template, LaTeX sources and figures) is in [`final_report/`](final_report/).

## 1. Setup (once per PC)

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Arduino side (IDE 2 or its bundled `arduino-cli`):
```
arduino-cli core update-index
arduino-cli core install arduino:mbed_nano@4.6.0
arduino-cli lib install ArduinoBLE@2.1.0 Harvard_TinyMLx@1.2.4-Alpha Arduino_LSM9DS1@1.1.1
```
ArduinoBLE must be 2.1.0: `B2_learned_compression/firmware/b2_encoder/ble_fix.cpp` depends on its internals.
On Windows the CLI is at `C:\Program Files\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe`.

Data (only for training and for the host sweeps; the firmware, device checks and demos work without it):
see `PROJECT_HISTORY.md` section 7 (6DMG into `data/raw/...`, Kodak24 into `data/kodak/...`, 8 DIV2K images into
`data/div2k_calib/`). Then build the B1 cache once: `cd B1_teach_a_gesture/python && python data6dmg.py`.

## 2. Build and flash

```
arduino-cli compile --fqbn arduino:mbed_nano:nano33ble B1_teach_a_gesture/firmware/b1_gesture
arduino-cli upload  --fqbn arduino:mbed_nano:nano33ble -p COM5 B1_teach_a_gesture/firmware/b1_gesture

arduino-cli compile --fqbn arduino:mbed_nano:nano33ble B2_learned_compression/firmware/b2_encoder
arduino-cli upload  --fqbn arduino:mbed_nano:nano33ble -p COM5 B2_learned_compression/firmware/b2_encoder
```
Use your own port (`arduino-cli board list`). The B2 build includes ArduinoBLE and takes several minutes the first
time. Only one sketch runs on the board at a time. If you change anything in `common/nanoml/`, run
`python tools/sync_engine.py` first: it copies the shared kernels into both sketches.

The PC library (same C sources, used by every host experiment and every board-vs-PC check) builds itself on first
import (`b1sim.py`, `b2c.py`) with `zig cc` from the `ziglang` package. Nothing to do by hand.

## 3. Run

Close the Arduino Serial Monitor first (the tools need the USB port). Run interactive scripts in a terminal you
can type into.

| What | Command (from the project's `python/` folder) |
|---|---|
| B1 live demo: teach six gestures, test, re-test the old ones | `python live_demo.py --teach all` |
| B1 teach one gesture by hand | `python teach_console.py`, then `teach twist_cw` |
| B2 live viewer over Bluetooth (keys: `S` start/stop, Up/Down budget, `1`-`9` channels, `E` switch encoder) | `python b2_viewer.py --link ble` |
| B2 live viewer over USB | `python b2_viewer.py --link serial` |

Full demo scripts and troubleshooting: `B1_teach_a_gesture/README_B1.md`, `B2_learned_compression/DEMO_B2.md`.

## 4. Reproduce the reported results

Every number in the final report has a result file in `*/results/`, dated in its name. The scripts below rewrite
those files. Board steps need the matching firmware flashed. Times are for a laptop CPU unless stated.

**B1** (in `B1_teach_a_gesture/python/`)

| Result in the report | Command | Writes |
|---|---|---|
| Base models (`wide_qat`, `wide_norm_qat`, 5 seeds) and pruning, then the split/bits and recipe tables | `python week3_b1.py --train-models` (training, about 4 min), `python week3_b1.py` (sweeps, about 6 min), `python week3_report_b1.py` | `results/b1_week3_runs.jsonl`, `results/b1_week3_report.md` |
| Forgetting curves (Figure 1), memory wall, Week 2 sweeps | `python experiments.py` (budget 175,104 B), `python week2_report_b1.py` | `results/b1_runs.jsonl`, `b1_report.md`, `b1_week2_curves.md`, `figs/b1_w2_curves.png` |
| Start-bias margin | `python margin_sweep_b1.py` | `results/b1_margin_sweep.json`, `.md` |
| Board: flash, RAM, latency, board = PC on 150 recordings | `python device_check.py --model wide_norm_qat` | `results/b1_device_check_<date>.json` |
| Board: full teaching protocol on visitor C1, board = PC | `python device_protocol.py --model wide_norm_qat --visitor C1 --split 3 --bits 4 --n-test 200` | `results/b1_device_protocol_C1_s3_b4_<date>.json` |
| Board: cost of each learner setting | `python week2_device_table_b1.py` | `results/b1_week2_device.md` |
| Axis map: live recordings under all 24 orientations | `python nano_dataset.py record --person <name> --reps 3`, then `python nano_dataset.py holds` | `results/b1_nano_holds_*.md`, `b1_nano_eval_*.md` |
| Live run (Table "live runs") | `python live_demo.py --teach all` | `results/b1_live_demo_<date>.log`, `.json` |

To switch the firmware between models: `python use_model.py wide_norm_qat` (deployed) or `python use_model.py wide_qat`
(Week 2), then compile and upload again.

**B2** (in `B2_learned_compression/`)

| Result in the report | Command | Writes |
|---|---|---|
| Encoder search and decoder ablation (Kaggle, T4, about 1 to 1.5 h) | `python kaggle/build_kernel.py --stage 1 --steps-explore 15000 --user <your Kaggle name> --push` | `runs/stage1/` |
| Final s222 + D3 model, QAT 4/5/6-bit, Swin decoder (Kaggle, about 4 to 5 h) | `python kaggle/build_kernel.py --stage 2 --enc s222 --final-dec D3 --user <your Kaggle name> --push` | `runs/stage2/` |
| Fast encoders p4, p8, thin s222 (Colab GPU) | `python colab/build_notebook.py`, run `colab/b2_fast_encoders.ipynb`, unzip its output | `runs/stage3_fast/` |
| Quality tables (every model, every k, PSNR / MS-SSIM / LPIPS) and plots | `python python/report_b2.py --runs runs`, `python python/week2_tables.py` | `results/b2_report.md`, `b2_week2_full_eval.md`, `results/figs/` |
| Put a trained encoder into the firmware | `python python/export_b2.py --ckpt runs/stage2/b2_out/qat_s222_D3_b5/model.pt` | `firmware/b2_encoder/src/b2/encoder_model.h` |
| Board: encode time, RAM, flash, board = PC (6,336 codes per encoder) | `python python/b2_device_check.py` and `--model 1` (fast encoder) | `results/b2_device_check_<date>.json` |
| Board: every explored encoder timed on the Nano | `python python/measure_encoders.py` | `results/b2_encoders_on_board_<date>.json` |
| BLE throughput and bitrate sweep | `python python/measure_link.py --link ble tput --ms 10000`, `... sweep --budgets 4000 3000 2000 1500 1000 500` | `results/b2_link_tput_ble_<date>.json`, `b2_link_sweep_ble_<date>.json` |
| Frame rate, stage times, link drops (live session) | `python python/b2_viewer.py --link ble` | `results/b2_live_<date>.csv` |

The trained checkpoints used in the report are already in `B2_learned_compression/runs/`, so the tables and the
board checks can be rerun without training.

## Versions, build flags and settings

| Item | Value |
|---|---|
| Board | Arduino Nano 33 BLE Sense, original revision (nRF52840, LSM9DS1), Harvard TinyML shield, OV7675 camera |
| Board core / FQBN | Arduino Mbed OS Nano Boards 4.6.0, `arduino:mbed_nano:nano33ble` |
| Libraries | ArduinoBLE 2.1.0, Harvard_TinyMLx 1.2.4-Alpha, Arduino_LSM9DS1 1.1.1 |
| Host | Windows 11, Python 3.12, packages and tested versions in `requirements.txt` |
| Firmware flags | core default `-Os`; `b2_enc.c` adds `#pragma GCC optimize("O3")`; `nm_ops.c`, `b1_learner.c`, `b2_enc.c` set `fp-contract=off` so the board and the PC round the same way |
| PC library flags | `zig cc -shared -O2 -std=c99 -ffp-contract=off` on the same C files |
| B1 model | `wide_norm_qat`: 1-D CNN 16-24-32-48 + dense 20, int8 (per-channel symmetric weights, per-tensor asymmetric activations), QAT 30 epochs, intensity normalisation in the model file |
| B1 learner | `B1_LEARN_BUDGET 175104` (measured free RAM 191,488 B minus 16 KB), `CFG split=3 bits=4 policy=2 evict=1 steps=60 lr=0.0003 bnew=4 brep=12 aug=1 imprint=1 seed=1234`, `margin=0.25` in live runs |
| B1 sensor | `AXIS 2 3 -1 3 2 1`, `SEG 1.2 0.6 25 250 500 200 400 2000` (`config.h`), IMU set to 119 Hz (delivers about 99 Hz) |
| B2 encoders | `qat_s222_D3_b5` (`ENC 0`, main) and `qat_p8_D3_b5` (`ENC 1`, fast), int8, 16 latent channels at 5 bits |
| B2 firmware | `B2_STREAMING 1`, `B2_K_MAX 12`, `B2_TX_OVERLAP 1`, `B2_BLE_GAP_US 30000`, `B2_HW_WATCHDOG_MS 30000`, camera 5 fps (`config.h`) |
| B2 link | BLE, ATT MTU 247 (244 B per notification), 30 ms pacing, 3 s heartbeat, 8 s host-silence reset |
| B2 training | DIV2K train HR, 128x128 crops, batch 16, Adam, one-cycle lr up to 5e-4, MSE with tail drop; 60k steps + 8k QAT steps; Kodak only for evaluation |

See `B1_teach_a_gesture/README_B1.md` and `B2_learned_compression/README_B2.md` for the step-by-step guides and every
measurement with its date and result file.
