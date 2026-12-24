# B1 live demo: all 14 original gestures re-taught, with the teaching pause (2026-12-05, night)

Third live run of the day, same board, person and learner. Changes since the second run
(`b1_live_reteach_demo_20261205.md`):
- all 14 originals are re-taught, not 10;
- after each teaching example the board ignores all movement for 2 s, and until it has been still for 0.3 s
  (`SEG_TEACH_GAP_MS`). The terminal then shows GO.

Run: `python live_demo.py --teach-only --teach-base --all-base --teach all` → `b1_live_demo_20261205_214054.json`
+ `.log`. Every original-gesture test is one try per gesture.

Correction (2026-12-24): the new gestures were 15/18 right after teaching (circles 9/12, twists 6/6), recounted
from `b1_live_demo_20261205_214054.json`. Earlier versions of this file said 16/18.

## 1. The three runs side by side

| | run 1: no re-teach | run 2: 10 re-taught | run 3: 14 re-taught + pause |
|---|---|---|---|
| originals right after re-teaching | – (30 % before teaching, Wii-trained) | 4/10 | 3/14 |
| originals at the end, after the six new gestures | 0/10 | 3/10 | 4/14 |
| new gestures right after teaching each | 14/18 | 15/18 | 15/18 |
| twists at the end, correct | 1/6 | 4/6 | **6/6** |
| twist mirror confusion | 1/6 | 2/6 | **0/6** |
| time between teaching examples | not measured | often 1–2 s (return strokes captured) | **2.9–7.4 s** (median 4.1 s) |
| junk teaching examples kept | 2 | 0 | 0 |
| replay buffer at the end | 590 entries | 210 | 100 (5 per gesture, no Wii entries left) |
| end of gesture → label | 56 ms | 56 ms | 55 ms |
| free SRAM | 15,360 B | 15,360 B | 15,360 B |

## 2. What the pause changed

- **Return strokes are no longer saved as examples.** The board was ready again 2.0–3.6 s after each example
  (median 2.0 s, 80 examples). The next example came 2.9–7.4 s after the previous one; in run 2 it was often
  1–2 s.
- **The examples are much more consistent:**
  - swipe examples took 0.48–0.87 s, except one of 1.41 s for swipe_left and one of 1.44 s for swipe_down;
  - in run 2 the swipe examples spread over 0.41–1.63 s;
  - twist_cw took 0.64–0.73 s.
- **The new gestures did as well as in run 2, and the twists better:**
  - 15/18 right after teaching;
  - twists 6/6 at the end, with no mirror confusion.
  - All three misses were circles: one circle_hor_cw called poke_left, and two circle_ver_ccw called swipe_left and
    poke_down.
- **The rules still caught two bad segments:** a 395 ms movement while teaching v_shape (the 400 ms rule) and a
  2.4 s one while teaching x_shape.

## 3. The original gestures are still not usable live

The originals scored 3/14 right after re-teaching and 4/14 at the end. The only ones correct at the end were
swipe_right, swipe_left, poke_left and poke_up.

1. **The training losses are high.** Re-taught pokes, V, X and swipe_downleft ended at 0.94–1.53, and the six new
   gestures at 1.01–1.54. In run 1 the new gestures ended at 0.29–0.64.
   - Only the layers after conv3 learn (5,636 weights); conv1–3 stay as trained on Wii data.
   - That has to separate 20 Nano gestures from 5 examples each.
   - The replay buffer now holds just those 100 examples.
2. **The last gesture taught takes over.** At the end, 6 of the 14 originals were called twist_ccw, the gesture
   taught last, all at low confidence (p 0.13–0.21). Its imprinted bias is set to tie with the best old gesture,
   and nothing trained afterwards pulls it back.
3. **The tests were still faster than the teaching.** Test swipes took 0.21–0.60 s, against mostly 0.6–0.75 s when
   taught. swipe_up (206 ms) was called swipe_right in both tests.
4. **V and X were not done the same way each time.** The five examples took 0.51–1.27 s for V and 0.51–1.95 s for X.

## 4. What to say about it
- **Live on-device learning works for new gestures:**
  - 15/18 right after teaching, twists 6/6 with no mirror confusion;
  - about 37 s of board training per gesture, inside the 175,104 B budget;
  - the board's predictions match the PC exactly.
- **The teaching protocol matters as much as the learner.** The 400 ms minimum and the 2 s pause gave consistent
  examples. With them, the twist result went from 1/6 to 6/6.
- **The 14 originals do not reach live accuracy** with the Wii-trained feature layers and 5 Nano examples each:
  3–4 correct out of 10 (run 2) or 14 (run 3). This is the sensor gap. Fixing it would need the feature layers trained on Nano data, not
  only the head.

## 5. Possible next steps (not done)
- Teach more examples per gesture: up to 8 fit the current teaching buffer (`B1_MAX_NEW`, 3,072 B).
- Reduce the recency bias: start a new gesture's bias below the best old gesture, not tied with it.
- Record a few Nano sessions per original gesture on the PC, and fine-tune the full model on them.
