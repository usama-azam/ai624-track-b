# B1 Week 2: on-board cost of each replay configuration

Measured on the Nano 33 BLE Sense (64 MHz Cortex-M4F), learning budget 175,104 B, `wide_qat` model, lr 0.0003. The board is taught visitor C1's 5 recordings of each of the 6 new gestures (sent over serial), trains itself after each gesture, then classifies 200 of C1's remaining recordings. The same run on the host DLL gives the agreement column (same C code). Built by `python/week2_device_table_b1.py`.

| configuration | replay slots | trained params | train time per gesture (s) | of which prefix / fwd+bwd (s) | inference (ms) | balanced acc, board | old / taught | twist mirror | balanced acc, host | board = host | SRAM free after (B) | file |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw, 8-bit (C1) | 90 | 10412 | 76.3 (min 75.0, max 77.3) | 0.6 / 75.2 | 37.5 | 0.884 | 0.92 / 0.85 | 0.04 | 0.884 | 100.0 % | 15360 | `b1_device_protocol_C1_s0_b8_20261205_190258.json` |
| conv3, 8-bit (C1) | 382 | 5636 | 36.6 (min 36.0, max 37.3) | 9.5 / 26.4 | 51.4 | 0.862 | 0.90 / 0.82 | 0.00 | 0.862 | 100.0 % | 15360 | `b1_device_protocol_C1_s3_b8_20261205_185024.json` |
| conv3, 4-bit (C1) | 749 | 5636 | 37.1 (min 36.4, max 37.8) | 9.5 / 26.8 | 51.4 | 0.847 | 0.90 / 0.79 | 0.00 | 0.847 | 100.0 % | 15360 | `b1_device_protocol_C1_s3_b4_20261205_184602.json` |
| conv3, 2-bit (C1) | 1465 | 5636 | 37.1 (min 36.5, max 37.7) | 9.5 / 26.8 | 51.4 | 0.817 | 0.92 / 0.72 | 0.04 | 0.817 | 100.0 % | 15360 | `b1_device_protocol_C1_s3_b2_20261205_185456.json` |
| gap, 8-bit (C1) | 3247 | 980 | 16.4 (min 16.3, max 16.5) | 14.7 / 0.9 | 59.2 | 0.776 | 0.92 / 0.63 | 0.00 | 0.776 | 100.0 % | 15360 | `b1_device_protocol_C1_s5_b8_20261205_190535.json` |

Training time is the board's own timer (DWT cycle counter / micros) for `b1_train_class` (60 SGD steps of 4 new + 12 replayed samples, plus adding the new samples to the buffer). "prefix" is the frozen int8 part of the network run on the new samples; fwd+bwd is the float training of the layers after the split. Free SRAM is the same for every configuration because the learner works inside one static 175,104 B arena; only how the arena is divided changes (replay slots vs trainable weights). Firmware: 355,856 B flash, 241,016 B static RAM. One visitor, 200 test recordings: compare configurations here only for cost; accuracy across all 7 visitors is in `b1_week2_curves.md`.

The first board run on 2026-12-05 (`b1_device_protocol_C1_s3_b4_20261205_125844.json`, balanced 0.776, twist mirror confusion 0.56) used lr 0.001 instead of the firmware and sweep value 0.0003; `device_protocol.py` now defaults to 0.0003, and this table only lists runs at the chosen lr.
