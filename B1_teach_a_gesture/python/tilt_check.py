"""10-second IMU map check from two held poses, in the hold YOU use (no swipes needed).

  pose 1  LEVEL:    chips up, USB cable toward your wrist, far edge pointing ahead     -> gravity gives UP
  pose 2  NOSE UP:  tip the FAR edge (the one away from you) up toward the ceiling      -> gravity gives FRONT
                    the gyro during the tilt must show a positive pitch (6DMG: nose up = pitch > 0)
RIGHT then follows from the sensor's handedness (2026-11-21 poses: right=+x, back=+y, up=+z => right = back x up).

    python tilt_check.py            # report only
    python tilt_check.py --apply    # also send the corrected AXIS to the board (until power-off / re-upload)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from b1_serial import Board

AX = "xyz"


def grab(b: Board, seconds: float) -> np.ndarray:
    b.ser.reset_input_buffer()
    rows, end = [], time.time() + seconds
    while time.time() < end:
        s = b.readline(0.2)
        if s and s.startswith("I "):
            p = s.split()
            if len(p) == 8:
                rows.append([float(v) for v in p[1:8]])
    return np.array(rows)


def name(v) -> str:
    i = int(np.argmax(np.abs(v)))
    return ("+" if v[i] > 0 else "-") + AX[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    b = Board(a.port)
    b.send("LIVE 0"); b.send("INFO"); time.sleep(0.5)
    cur = [1, 3, 2, 3, 1, -2]
    for _ in range(20):
        s = b.readline(0.3)
        if s and s.startswith("INFO"):
            cur = json.loads(s[5:])["axis"]; break
    print(f"\n  map on the board now: AXIS {' '.join(map(str, cur))}")
    b.send("STREAM 1")

    input("\n  POSE 1 - LEVEL: chips up, USB cable toward your wrist, far edge pointing ahead.\n"
          "  Hold it there, press Enter, keep still 2 s...")
    lv = grab(b, 2.0)
    input("\n  POSE 2 - NOSE UP: press Enter, then within 1 s tip the FAR edge (away from you) up\n"
          "  toward the ceiling (about 60-90 deg) and hold it there until 'done'...")
    tl = grab(b, 4.0)
    print("  done")
    b.send("STREAM 0"); b.send("LIVE 1"); time.sleep(0.3)
    if len(lv) < 100 or len(tl) < 200:
        raise SystemExit("not enough IMU samples - is the board streaming?")

    up = lv[:, 1:4].mean(0)
    front = tl[-60:, 1:4].mean(0)                  # gravity reads +1 g on the axis now pointing up = old FRONT
    gb = lv[:, 4:7].mean(0)
    t = (tl[:, 0] - tl[0, 0]) / 1e6
    turn = np.trapezoid(tl[:, 4:7] - gb, t, axis=0)     # deg about each board axis during the tilt
    ui = int(np.argmax(np.abs(up))); us = int(np.sign(up[ui]))
    if abs(front[ui]) > 0.5 or np.degrees(np.arccos(np.clip(up @ front / (np.linalg.norm(up) * np.linalg.norm(front)), -1, 1))) < 40:
        b.close()
        raise SystemExit(f"\n  POSE 2 was not tipped far enough (gravity still {np.round(front, 2)} g, rotation {np.round(turn, 0)} deg)."
                         "\n  Nothing was changed on the board. Run it again and tip the far edge up by 60-90 deg.")
    f2 = front.copy(); f2[ui] = 0
    fi = int(np.argmax(np.abs(f2))); fs = int(np.sign(f2[fi]))
    e_up = np.zeros(3); e_up[ui] = us
    e_back = np.zeros(3); e_back[fi] = -fs
    e_right = np.cross(e_back, e_up)
    ri = int(np.argmax(np.abs(e_right))); rs = int(np.sign(e_right[ri]))
    bi, bs = fi, -fs
    new = [rs * (ri + 1), us * (ui + 1), bs * (bi + 1), us * (ui + 1), rs * (ri + 1), -bs * (bi + 1)]
    pitch = turn[ri] * rs                           # rotation about RIGHT = 6DMG pitch, must be > 0 for nose up

    print("\n" + "=" * 66)
    print(f"  level   : gravity {np.round(up, 2)} g  -> UP    = board {name(up)}")
    print(f"  nose up : gravity {np.round(front, 2)} g  -> FRONT = board {('+' if fs > 0 else '-') + AX[fi]}"
          f"  (so the USB end is board {('+' if bs > 0 else '-') + AX[bi]})")
    print(f"  RIGHT   = board {('+' if rs > 0 else '-') + AX[ri]}  (sensor handedness)")
    print(f"  gyro during the tilt: {np.round(turn, 0)} deg about x,y,z -> pitch {pitch:+.0f} deg "
          f"({'OK' if pitch > 30 else 'CHECK: expected a large positive pitch'})")
    same = list(map(int, cur)) == new
    print(f"\n  map on the board : AXIS {' '.join(map(str, cur))}")
    print(f"  map for your hold: AXIS {' '.join(map(str, new))}   -> {'SAME - map is right' if same else 'DIFFERENT'}")
    if not same and a.apply:
        b.send("AXIS " + " ".join(map(str, new))); time.sleep(0.5)
        print(f"  sent AXIS {' '.join(map(str, new))} to the board (until power-off / re-upload)")
    out = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), current=cur, derived=new, same=same,
               level_acc=up.tolist(), noseup_acc=front.tolist(), tilt_turn_deg=turn.tolist(), pitch_deg=float(pitch))
    f = __import__("pathlib").Path(__file__).resolve().parent.parent / "results" / \
        f"b1_tilt_check_{time.strftime('%Y%m%d_%H%M%S')}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"  saved {f}")
    b.close()
    input("\n  Press Enter to close.")


if __name__ == "__main__":
    main()
