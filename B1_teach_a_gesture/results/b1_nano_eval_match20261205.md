# Nano recordings scored offline (2026-12-17 08:16)

36 recordings from ['match20261205']; the board's motion threshold found a movement in 24. Median movement 0.24 g (23 % of 6DMG's 1.06 g), rotation 1.6 rad/s (21 % of 7.8), duration 1.90 s.

| model | all | movement found | base gestures | swipe_right | swipe_left | swipe_up | swipe_down | swipe_upright | swipe_upleft | swipe_downright | swipe_downleft | poke_right | poke_left | poke_up | poke_down | v_shape | x_shape |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wide_qat | 0.25 (9/36) | 0.21 (5/24) | 0.25 | 8/10 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| wide_norm_qat | 0.22 (8/36) | 0.21 (5/24) | 0.22 | 5/10 | 2/2 | 0/2 | 0/2 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |

Only the pre-trained int8 network is scored (the 14 base gestures; taught gestures need the board).
Each recording is cut with the firmware's segmentation rule and goes through the firmware's preprocessing (host build).
