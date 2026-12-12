# B1 live demo with the original gestures re-taught on the Nano, 2026-12-05 (evening)

Same board, person and learner as the first demo of the day (`b1_live_teach_demo_20261205.md`), with the fix from
that run:
- teaching examples under 400 ms are rejected;
- the 10 original gestures are taught again with the Nano before the six new ones. A re-taught gesture moves its
  head row halfway to the imprinted row, and its 40 Wii replay entries are replaced by the 5 Nano examples.

Run: `python live_demo.py --teach-only --teach-base --teach all` → `b1_live_demo_20261205_210409.json` + `.log`.
Every test is one try per gesture, so differences of 1–3 out of 10 are within chance.

## 1. Compared with the first demo

| | first demo (no re-teach) | this run (originals re-taught) |
|---|---|---|
| original gestures before the new ones are taught | 6/20 = 30 % (Wii-trained, earlier session) | **4/10** right after re-teaching |
| original gestures after teaching the six new ones | **0/10** (7 called circle_ver_ccw) | **3/10** |
| new gestures right after teaching each | 14/18 = 78 % | **15/18 = 83 %** |
| twists at the end, correct | 1/6 | **4/6** |
| twist mirror confusion | 1/6 | 2/6 (both twist_ccw called twist_cw) |
| junk examples kept for teaching | 2 (206 ms, 231 ms) | **0** |
| training per gesture on the board | 36–37 s | 36–39 s |
| end of gesture → label | 56 ms | 56 ms |
| free SRAM after the run | 15,360 B | 15,360 B |

- **The new labels no longer take over.** Before, almost every movement became a taught gesture (7 of 10 were
  circle_ver_ccw). After the six new gestures this time, the wrong answers were spread out (swipes, twists).
  3 originals stayed correct: swipe_right, poke_right and poke_left.
- **The twists held up:** 4/6 at the end, against 1/6 before. They were done at the taught speed this time:
  - in the test: 0.85–1.03 s, except one twist_ccw at 0.44 s;
  - when taught: 0.63–1.07 s.
- **The original gestures are still weak live:** 3–4 of 10.

## 2. Teaching

| gesture | examples (ms) | train | loss | live test after teaching |
|---|---|---|---|---|
| swipe_right (re-taught) | 560–734 | 36.2 s | 0.363 | – |
| swipe_left (re-taught) | 412–1427 | 36.2 s | 0.622 | – |
| swipe_up (re-taught) | 495–1451 | 36.7 s | 0.321 | – |
| swipe_down (re-taught) | 461–1625 | 37.0 s | 0.343 | – |
| poke_right / left / up / down (re-taught) | 916–1593 | 36.3–37.6 s | 0.40 / 0.39 / 0.55 / 1.07 | – |
| v_shape / x_shape (re-taught) | 569–1940 | 37.7 / 38.0 s | 1.04 / 0.97 | – |
| circle_hor_cw | 1164–1305 | 37.5 s | 0.844 | **3/3** |
| circle_hor_ccw | 1106–1271 | 37.5 s | 1.047 | 0/3 (all called circle_hor_cw) |
| circle_ver_cw | 809–1329 | 38.0 s | 0.681 | **3/3** |
| circle_ver_ccw | 1032–1336 | 38.5 s | 0.973 | **3/3** |
| twist_cw | 627–907 | 37.9 s | 1.019 | **3/3** |
| twist_ccw | 867–1073 | 38.6 s | 1.043 | **3/3** |

- **The 400 ms rule caught one bump:** a 255 ms movement while teaching swipe_right; the board asked for another
  repetition. The 200 ms rule caught three more shorter ones, and three 2.4 s "too long" segments came from
  moving around. Every example kept was at least 412 ms.
- **Re-teaching the 10 originals took 6.2 min of board training** (36–38 s each), or 45–54 s per gesture including
  the five repetitions.
- **Final losses are higher than in the first demo:** 0.68–1.05 for the new gestures, against 0.29–0.64. The
  competing classes are now Nano examples too, so separating them is harder, and the replay buffer is much
  smaller: 210 entries at the end against 590. It now holds:
  - the 4 diagonal swipes that were not re-taught, at 40 Wii entries each;
  - the 16 taught or re-taught gestures, at 5 each.
- **Two pairs are still confused:**
  - circle_hor_ccw was taught but always called circle_hor_cw: the two horizontal circles are mirror images;
  - pokes, V and X ended with losses near 1.0.

## 3. Why the originals are still weak

1. **They were tested faster than they were taught.** In the tests 7 of the 8 swipes took 0.28–0.64 s; the swipe
   teaching examples took 0.41–1.63 s, with 12 of 20 over 0.7 s. The two clearest errors were swipe_up called
   swipe_right (p 0.63 and 0.56), both under 0.36 s.
2. **Four originals were not re-taught:** the diagonal swipes (upright, upleft, downright, downleft). They are still
   Wii-trained and keep 40 replay entries each. swipe_downleft took 3 of the 20 answers on the originals
   (swipe_left twice, x_shape once).
3. **There were only 5 examples per gesture, with a lot of spread:** swipe_down examples took 0.46–1.63 s.

## 4. Next steps
- Re-teach all 14 originals (`--all-base`). This adds about 4 min and removes the 4 Wii-only diagonal classes.
- Teach and test at one fixed pace, or vary the pace on purpose within the five examples.
- Report the twist result, 4/6 at the end against 1/6 before, together with the speed advice. The forgetting
  check on the originals (3/10) should still be called weak.
