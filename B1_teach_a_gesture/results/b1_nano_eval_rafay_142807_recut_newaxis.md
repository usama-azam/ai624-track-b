# Nano recordings scored offline (2026-12-17 11:18)

Files: rafay_20261217_142807.npz. Axis map: 2 3 -1 3 2 1. 42 recordings were cut to their last 3.5 s (stale samples in front, see read_file).

42 recordings from ['rafay']; the board's motion threshold found a movement in 42. Median movement 1.01 g (95 % of 6DMG's 1.06 g), rotation 3.1 rad/s (40 % of 7.8), duration 0.90 s.

| model | all | movement found | base gestures | swipe_right | swipe_left | swipe_up | swipe_down | swipe_upright | swipe_upleft | swipe_downright | swipe_downleft | poke_right | poke_left | poke_up | poke_down | v_shape | x_shape |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wide_qat | 0.76 (32/42) | 0.76 (32/42) | 0.76 | 3/3 | 2/3 | 3/3 | 3/3 | 2/3 | 0/3 | 0/3 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 | 3/3 |
| wide_norm_qat | 0.90 (38/42) | 0.90 (38/42) | 0.90 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 0/3 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |

Only the pre-trained int8 network is scored (the 14 base gestures; taught gestures need the board).
Each recording is cut with the firmware's segmentation rule and goes through the firmware's preprocessing (host build).
