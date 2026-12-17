# B1 Week 3: why the original gestures fail live (measured)

Built by `python/week3_gap_b1.py` from data already in the repo. No board needed.

## 1. The live gestures were about four times gentler than the dataset

| | recordings | peak movement acceleration, g (p10 / median / p90) | peak rotation, rad/s | duration, s |
|---|---|---|---|---|
| 6DMG visitors, 14 base gestures | 980 | 0.24 / 1.06 / 2.41 | 2.1 / 7.8 / 13.5 | 0.50 / 0.92 / 1.60 |
| live Nano attempts, 2026-12-05 | 36 | 0.10 / 0.24 / 0.77 | 0.8 / 1.6 / 3.3 | 0.74 / 1.91 / 4.87 |

Median live movement is 23 % of the dataset's, median rotation 21 %. In 12 of the 36 attempts the board's motion threshold found no movement at all.

## 2. Recorded visitors, movement scaled down (int8 firmware path, 980 recordings)

| model | 100 % | 70 % | 50 % | 35 % | 25 % | 15 % | live attempts (36) |
|---|---|---|---|---|---|---|---|
| wide_qat | 0.912 | 0.903 | 0.863 | 0.755 | 0.576 | 0.340 | 9/36 (8 of them swipe_right) |
| wide_norm_qat | 0.928 | 0.929 | 0.929 | 0.928 | 0.920 | 0.884 | 8/36 (5 of them swipe_right) |
| pruned67 | 0.911 | 0.862 | 0.772 | 0.599 | 0.451 | 0.291 | 9/36 (7 of them swipe_right) |
| pruned67_norm | 0.927 | 0.926 | 0.924 | 0.922 | 0.917 | 0.867 | 12/36 (7 of them swipe_right) |

`*_norm*` models use the intensity normalisation in `b1_preprocess` (blob version 2). Scaling: acc about its mean over the recording, gyro about zero.

## 3. Shape of the live signals against the 6DMG templates (correlation, amplitude-free)

| | acceleration | rotation |
|---|---|---|
| 6DMG visitors with their own gesture's template | 0.76 | 0.73 |
| live attempts, axis map on the board (1 3 2 / 3 1 -2) | 0.08 | 0.21 |
| live attempts, best of all 48 acc maps / 48 gyro maps | 0.23 with [2, 3, -1] | 0.21 with [3, 1, -2] |

The gyro map on the board is the best of the 48. No acceleration map comes near the dataset's own score, so a wrong axis map does not explain it. A likely reason (not tested): at 0.1-0.3 g of movement the accelerometer mostly sees the tilt of the board, not the stroke. The live attempts differ from the dataset in shape as well as in size, and no model scores them (table 2, last column). Whether dataset-like gestures on the Nano are recognised is therefore still open: record them with `python nano_dataset.py record` and score them with `python nano_dataset.py eval`.

## 4. The firmware's segmentation is not the problem

The board's motion-threshold rule applied to the 980 visitor recordings: one movement in 968, none in 10, two in 2. Accuracy on the whole recording 0.912, on the firmware's cut 0.908 (`wide_qat`).

