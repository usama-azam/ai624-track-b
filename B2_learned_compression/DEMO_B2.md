# B2 live demo — from a fresh PC to the three demonstrations

Everything needed is in the repo: firmware (both encoders), the trained decoders (`runs/`), the viewer.
No dataset, no training and no GPU are needed for the demo. Windows 11 + PowerShell assumed; paths are relative
to the repo root `ai624-track-b\` unless they start with `..`.

## 1. One-time setup (~20 min, mostly downloads)
1. **Python 3.12** (64-bit, python.org). Create the venv **next to** the repo (the commands below expect it there):
   ```
   cd <folder that contains ai624-track-b>
   py -3.12 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r ai624-track-b\requirements.txt
   ```
2. **Arduino CLI** (or Arduino IDE 2, which bundles it): `winget install ArduinoSA.CLI`, then
   ```
   arduino-cli core update-index
   arduino-cli core install arduino:mbed_nano@4.6.0
   arduino-cli lib install ArduinoBLE@2.1.0 Harvard_TinyMLx Arduino_LSM9DS1
   ```
   Use **ArduinoBLE 2.1.0**: `firmware/b2_encoder/ble_fix.cpp` reaches into its internals (link-drop fix).
   With the IDE: Boards Manager → *Arduino Mbed OS Nano Boards* 4.6.0; Library Manager → the three libraries.
3. Windows: Bluetooth on. Close any Arduino Serial Monitor before running a tool (it holds the USB port).

## 2. Flash the board (once per firmware change)
Board: Arduino Nano 33 BLE Sense + TinyML shield + OV7675 camera, on USB. Find its port with `arduino-cli board list`.
```
cd B2_learned_compression
arduino-cli compile --fqbn arduino:mbed_nano:nano33ble firmware/b2_encoder        # first time >10 min (ArduinoBLE)
arduino-cli upload  --fqbn arduino:mbed_nano:nano33ble -p COM5 firmware/b2_encoder   # your COM port
```
If the board does not show up at all (crashed firmware): **double-tap the reset button** — the orange LED pulses
(bootloader), a new COM port appears; upload to that port.

Optional check (1 min): the board and the PC compute the same codes, for each encoder:
```
cd B2_learned_compression\python
..\..\..\.venv\Scripts\python.exe b2_device_check.py --no-ref            # encoder 0 (s222)
..\..\..\.venv\Scripts\python.exe b2_device_check.py --no-ref --model 1  # encoder 1 (p8)
```
Expected: `agreement frame i: 6336/6336 codes identical` three times each.

## 3. Run the viewer
**Open a normal PowerShell and `cd` into the python folder first** (the paths are relative):
```
cd <...>\ai624-track-b\B2_learned_compression\python
..\..\..\.venv\Scripts\python.exe b2_viewer.py --link ble --decab-dir ..\runs\stage2\b2_out
```
It connects over BLE (~5 s), loads both decoders (s222 and p8) and the four D1–D4 pairs.
USB fallback if BLE is unavailable: `--link serial` (same frames over the cable; overlapped sending is BLE-only).

| key | action |
|---|---|
| `S` | start / stop the live stream |
| `UP` / `DOWN` | raise / lower the emulated link budget (×1.25 per press, 200–4,000 B/s) |
| `0` | budget off (fixed k) |
| `1`–`9`, `+`, `-` | fixed number of channels k |
| `E` | switch the board's encoder: s222 (main codec) ↔ p8 (fast); takes ~3 s |
| `P` | Demo 2: one frame, all 16 channels, shown decoded with k = 1 … 16 |
| `R` | Demo 3: one raw frame (~7 s over BLE) through the D1–D4 pairs at k = 1, 3, 6, 12 |
| any key | close a grid |
| `Q` | quit (always quit with Q: it stops the stream on the board) |

## 4. Suggested order (~5 min) and what to say
1. **`S`** — live stream, s222, 12 channels, a frame every ~2.4 s. Panel: capture / encode / transmit / decode times.
2. **Demo 1 (`DOWN` ×4–5, then `UP`)** — the budget drops to ~300 B/s, k falls to 1–2 and the image loses colour
   and detail; `UP` brings it back. *The encoder computed all channels once, ordered by importance (tail-drop
   training); rate control just sends the first k — no re-encoding.*
3. **Demo 2 (`P`)** — k=1–2 rough shapes, k=3 colours, k≈6 sharp, no visible change after ~10–12 (why streaming is
   capped at 12).
4. **Demo 3 (`R`)** — D1 (smallest decoder) never gets the colours right, D2–D4 do from k=3, at k=1 all are equally
   poor: *a larger decoder recovers quality from the same weak encoder and payload, but cannot invent information
   that was not sent.* (Pairs trained with s222, encoded on the PC; independent of what runs on the board.)
5. **`E`** — fast encoder p8 (exploration result): ~0.8 s per frame (1.25 fps) vs 2.4 s, 5× fewer MACs, equal
   quality at 3–6 channels, −0.46 dB at full rate. At the same budget the faster encoder sends more frames with
   fewer channels each. `E` again → back to s222.

Numbers to quote are in `README_B2.md` (sections "Frame rate", "s222 back as the main codec", "Two encoders").

## 5. If something goes wrong
| symptom | cause / fix |
|---|---|
| `python.exe is not recognized` | you are not in `B2_learned_compression\python` (`cd` there first) |
| `device 'AI624-B2' not found` | board not powered / still booting, or another program holds the link: close it, wait 10 s, retry (the viewer also sends `DISC` over USB and retries) |
| image freezes, panel says `(DOWN)` | BLE link drop (about one every 1–3 min at ~1 fps). The board notices the silent PC after ~8 s, resets itself and the viewer reconnects and restores encoder/budget — ~15–20 s, no action needed. Press `S` if streaming does not resume |
| `could not open port 'COM5'` | Serial Monitor or another script holds the port; close it |
| board missing from `arduino-cli board list` | double-tap reset (bootloader), upload again |

Why did it restart? With the viewer closed:
```
..\..\..\.venv\Scripts\python.exe -c "import serial,time;s=serial.Serial('COM5',115200,timeout=1);time.sleep(.5);s.write(b'INFO\n');time.sleep(1);print(s.read(4000).decode())"
```
`reset_reason`: `soft` = BLE-drop recovery, `watchdog` = firmware hang/crash caught by the 30 s watchdog,
`pin` = reset button or upload. Every viewer run is logged to `results/b2_live_<time>.csv` (one row per frame,
including the encoder).

## 6. Reproducing the frame-rate measurements
```
..\..\..\.venv\Scripts\python.exe b2_rate_test.py --seconds 150 "s222=ENC 0;K 12" "p8=ENC 1;K 12"
```
