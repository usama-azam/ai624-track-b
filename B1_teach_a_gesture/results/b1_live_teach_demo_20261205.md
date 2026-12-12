# B1 live teaching demo, 2026-12-05

Everything ran on the Nano 33 BLE Sense with its own IMU: gesture capture, segmentation, inference, training and
replay. The PC only printed the prompts. The board started from the pre-trained `wide_qat` model with the deployed
learner (latent replay at conv3, 4-bit, lr 0.0003, 175,104 B budget). One person did every gesture, following
`motion_guide/B1_motion_guide_3d.html`.
Run: `python live_demo.py --teach-only --teach all` → `b1_live_demo_20261205_203232.json` + `.log`.

## 1. Teaching six new gestures (5 examples each)

| gesture taught | train time on board | final loss | examples rejected | live test right after teaching |
|---|---|---|---|---|
| circle horizontal clockwise | 36.1 s | 0.289 | 2 | 2/3 (1 not detected) |
| circle horizontal anticlockwise | 36.5 s | 0.370 | 0 | **3/3** |
| circle vertical clockwise | 36.4 s | 0.353 | 0 | **3/3** |
| circle vertical anticlockwise | 37.2 s | 0.320 | 0 | 1/3 (1 called the clockwise circle, 1 not detected) |
| twist clockwise | 37.1 s | 0.643 | 0 | 2/3 (1 called swipe down) |
| twist anticlockwise | 37.2 s | 0.450 | 0 | **3/3** |
| **total** | 36–37 s each | | | **14/18 = 78 %**, 2 not detected, 2 wrong |

- **The board learns new gestures from 5 live examples.** Each one was recognised right after teaching, at
  confidence p = 0.25–0.69.
- **Training time matches the measurement on recorded data** (36–38 s per gesture). Free SRAM stayed at 15,360 B
  throughout; the static RAM is 241,048 B.
- **Two teaching examples were not real gestures.** The first example of the anticlockwise horizontal circle lasted
  231 ms and the first of the clockwise twist 206 ms; the other 28 lasted 0.77–1.84 s. These were short bumps when
  the board was picked up after pressing Enter, and the board kept them as examples. Clockwise twist has the highest
  loss (0.643) and its test was 2/3, which is consistent with training on one junk example out of five.
  → Fix: reject teaching segments shorter than ~400 ms (the minimum is 200 ms now).

## 2. Forgetting check: the original gestures after teaching

| | correct | not detected | most common answer |
|---|---|---|---|
| 10 base gestures after teaching (1 try each) | **0/10** | 0 | circle vertical anticlockwise (7 of 10) |
| for comparison: 20 base gestures before teaching, earlier session today (`b1_live_web_20261205_202132_progress.json`) | 6/20 (30 %) | 0 | – |
| for comparison: recorded visitors, host and board (`b1_week2_curves.md`) | old gestures 0.87 after all six | – | – |

- **On the live sensor the original gestures were already weak before teaching** (30 %), and after teaching they
  dropped to 0 %. Almost every live movement was given one of the newly taught labels, most often the vertical
  anticlockwise circle.
- **This is not the forgetting seen on recorded data.** On the visitors' 6DMG recordings the old gestures stay at
  0.87 with replay. The difference is the sensor:
  - the original 14 gestures were learned only from Wii-remote recordings, and replay keeps those alive;
  - the six new gestures were learned from this Nano, held by this person;
  - so a live Nano movement is now closer to the taught gestures than to the Wii-recorded originals, and the new
    labels win.
- The low confidences (p 0.18–0.65) on the original gestures, before and after teaching, point the same way.
- The base gestures here were also done faster than in teaching: swipes 0.41–0.61 s.
  → Next step: teach the original gestures too, a few live examples each, with the same on-board learner. The
  learner treats them as new classes and would then have Nano examples for all 20. This is the "sensor domain gap"
  item in PROJECT_HISTORY.

## 3. Twist pair at the end (alternating, 3 each)

| target | board said (p) | gesture length |
|---|---|---|
| twist clockwise | **twist clockwise** (0.48) | 1056 ms |
| twist anticlockwise | swipe down (0.31) | 421 ms |
| twist clockwise | twist anticlockwise (0.36) | 578 ms |
| twist anticlockwise | swipe down (0.42) | 553 ms |
| twist clockwise | swipe up (0.22) | 850 ms |
| twist anticlockwise | circle vertical anticlockwise (0.28) | 503 ms |

- **Twist mirror confusion: 1 of 6.** Only one twist got the other twist's label; most errors went to swipes and
  circles instead.
- Right after teaching, the twists scored 5/6. At the end only 1/6 was correct, and these twists were about half as
  long (0.42–0.58 s for anticlockwise) as the examples used to teach them (0.99–1.39 s). Faster, smaller flicks
  look like a different gesture to the board.
  → Do the twists at the speed they were taught (about 1 s, turn and back), or teach them with more varied speeds.

## 4. Timing

- End of gesture → label: **56 ms** (inference 51.4 ms + preprocessing 1.1 ms), plus the 250 ms of stillness the
  board waits for to decide that the gesture has ended.
- No prompted gesture was split into two (0 extra triggers in 34 prompts).
- 10 movements were detected between prompts, while no gesture was asked for: 3 during the taught tests, 2 in the
  forgetting check and 5 in the twist test. These come from getting ready and lowering the arm; the 500 ms pause
  after each gesture does not cover them.

## 5. What to say about it

1. **What works:** on-device continual learning works live.
   - The board learned six new gestures from five examples each, in about 37 s per gesture, inside the 175 KB budget.
   - It recognised the taught gestures 78 % of the time straight after teaching.
   - Its predictions match the PC bit for bit (200/200 in `b1_week2_device.md`).
2. **What doesn't:** the original 14 gestures, learned from a different sensor, do not transfer to the Nano: 30 %
   live before teaching, 0 % after. The taught classes dominate live predictions.
3. **What to change:** teach the original gestures on the Nano too; reject teaching examples under ~400 ms; teach and
   test at the same speed.
