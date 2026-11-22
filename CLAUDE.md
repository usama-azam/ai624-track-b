# Instructions for Claude Code in this repo

AI624 (LUMS, Fall 2026) Track B course project on an Arduino Nano 33 BLE Sense: B1 on-device continual gesture
learning + B2 learned image compression over BLE.

**Read [`PROJECT_HISTORY.md`](PROJECT_HISTORY.md) first.** It has the decisions, all measured results, the fixes
already made, and the open work list (section 6). Detailed run guides: `B1_teach_a_gesture/README_B1.md`,
`B2_learned_compression/README_B2.md`.

Working rules for this project:
- The same C sources run on the board and in a PC DLL (host/device agreement). Edit shared kernels only in
  `common/nanoml/`, then run `python tools/sync_engine.py`; never during a running B1 sweep.
- Keep the fixed B1 learning budget (175,104 B) and the measured numbers in the READMEs consistent; record new
  measurements in the READMEs with their date and result file.
- `data/` is not in git (third-party datasets); see PROJECT_HISTORY.md section 7 to download it.
- Board-side tools need the USB serial port free (close the Arduino Serial Monitor). Interactive scripts
  (`calibrate_axes_static.py`, `teach_console.py`) must run in a terminal the user can type into.
- Arduino CLI on Windows: `C:\Program Files\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe`,
  FQBN `arduino:mbed_nano:nano33ble`. Compiles with ArduinoBLE are slow (minutes); run them in the background.
- Kaggle training kernels are built by `B2_learned_compression/kaggle/build_kernel.py`; pass `--user` with your
  own Kaggle username.
