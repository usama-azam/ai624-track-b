# Nano recordings scored offline (2026-12-17 11:18)

Files: rafay_20261217_155823.npz. Axis map: as stored with each file. 15 recordings were cut to their last 3.5 s (stale samples in front, see read_file).

15 recordings from ['rafay']; the board's motion threshold found a movement in 15. Median movement 0.79 g (75 % of 6DMG's 1.06 g), rotation 2.9 rad/s (37 % of 7.8), duration 0.90 s.

| model | all | movement found | base gestures | swipe_right | swipe_left | swipe_up | swipe_down | swipe_upright |
|---|---|---|---|---|---|---|---|---|
| wide_qat | 0.93 (14/15) | 0.93 (14/15) | 0.93 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 |
| wide_norm_qat | 0.93 (14/15) | 0.93 (14/15) | 0.93 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 |

Only the pre-trained int8 network is scored (the 14 base gestures; taught gestures need the board).
Each recording is cut with the firmware's segmentation rule and goes through the firmware's preprocessing (host build).
