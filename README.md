# AI624 Track B — B1 (Teach-a-Gesture) + B2 (Adaptive-bitrate learned compression)

**New here? Start with [`PROJECT_HISTORY.md`](PROJECT_HISTORY.md)**: status, all results, decisions, fixes and
the remaining work. The datasets in `data/` are not in the repo; section 7 of that file says how to get them.

Board: **original Arduino Nano 33 BLE Sense** (LSM9DS1) + TinyML shield + OV7675 camera.
Toolchain verified on this PC: Arduino IDE 2 (bundled arduino-cli 1.4.x), **Arduino Mbed OS Nano Boards 4.6.0**,
Harvard_TinyMLx 1.2.4-Alpha, Arduino_LSM9DS1 1.1.1, ArduinoBLE (latest), Python 3.12, torch 2.12 (CPU).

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

## One-time setup on a new PC
```
pip install -r requirements.txt
```
Arduino IDE → Boards Manager: *Arduino Mbed OS Nano Boards* (4.6.0).
Library Manager: *Harvard_TinyMLx*, *Arduino_LSM9DS1*, *ArduinoBLE 2.1.0* (`ble_fix.cpp` depends on its internals).

See `B1_teach_a_gesture/README_B1.md` and `B2_learned_compression/README_B2.md` for the step-by-step guides.
