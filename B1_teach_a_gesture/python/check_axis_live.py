"""Live check (and fix) of the IMU -> 6DMG axis map using real swipes, in the way YOU hold the board.

The 6DMG convention, verified against the dataset's tracked position (2026-12-05):
  acc.x = RIGHT, acc.y = UP, acc.z = BACK (towards the user), in g
  swipe_right: +0.49 m along x, acc.x positive first, yaw negative (-2.6 rad/s)
  swipe_up:    +0.43 m along y, acc.y positive first, pitch positive (+2.4 rad/s)
  yaw = rotation about UP, pitch = about RIGHT, roll = about FRONT (cw twist > 0)

The script streams the raw board IMU while you do swipes, finds which board axis really points right / up from
the motion itself (gravity at rest -> up; right-vs-left acceleration -> right; the third axis follows from the
sensor's handedness measured in the 2026-11-21 pose calibration), checks the gyro signs against the dataset,
compares with the map on the board, and shows what the model predicted for each swipe.

    python check_axis_live.py            # check only
    python check_axis_live.py --apply    # also send the corrected AXIS to the board (until power-off)
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np

from b1_serial import Board

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
SEQ = ["swipe_right", "swipe_left", "swipe_up", "swipe_down"]
HOW = {"swipe_right": "move the board ~30 cm to the RIGHT", "swipe_left": "move the board ~30 cm to the LEFT",
       "swipe_up": "move the board ~30 cm UP", "swipe_down": "move the board ~30 cm DOWN"}
AX = "xyz"


def reader(b, q, stop, log):
    while not stop.is_set():
        s = b.readline(0.2)
        if s:
            log.write(f"{time.time():.3f} {s}\n"); log.flush()   # flushed per line so watch_log.py can follow it
            q.put(s)


def drain(q):
    out = []
    while True:
        try:
            out.append(q.get_nowait())
        except queue.Empty:
            return out


def collect(q, seconds):
    end, imu, preds = time.time() + seconds, [], []
    while time.time() < end:
        try:
            s = q.get(timeout=0.05)
        except queue.Empty:
            continue
        if s.startswith("I "):
            p = s.split()
            if len(p) == 8:
                imu.append([float(v) for v in p[1:8]])
        elif s.startswith("G "):
            preds.append(dict(x.split("=", 1) for x in s.split()[1:] if "=" in x).get("name", "?"))
    return np.array(imu), preds


def features(x, rest_acc, bias):
    """board-frame acceleration lobe (first half minus second half of the motion) and mean gyro (deg/s)"""
    a = x[:, 1:4] - rest_acc
    g = x[:, 4:7] - bias
    e = np.linalg.norm(a, axis=1) + np.linalg.norm(g, axis=1) / 100.0
    idx = np.where(e > 0.3 * e.max())[0]
    if len(idx) < 6:
        return None
    s, t = idx[0], idx[-1] + 1
    mid = (s + t) // 2
    return dict(lobe=a[s:mid].mean(0) - a[mid:t].mean(0), gyro=g[s:t].mean(0), peak=float(e.max()), n=int(t - s))


def signed_axis(v, exclude=()):
    v = np.array(v, float).copy()
    for i in exclude:
        v[i] = 0
    i = int(np.argmax(np.abs(v)))
    return i, (1 if v[i] > 0 else -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--apply", action="store_true", help="send the corrected AXIS command to the board")
    a = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    tag = time.strftime("%Y%m%d_%H%M%S")
    log = open(RESULTS / f"b1_axis_live_{tag}.log", "w")
    b = Board(a.port)
    q, stop = queue.Queue(), threading.Event()
    threading.Thread(target=reader, args=(b, q, stop, log), daemon=True).start()
    b.send("STREAM 0"); b.send("LIVE 1"); b.send("INFO"); time.sleep(1.0)
    info = next((json.loads(s[5:]) for s in drain(q) if s.startswith("INFO")), {})
    cur = info.get("axis", [1, 3, 2, 3, 1, -2])
    print(f"\n  map on the board now: AXIS {' '.join(map(str, cur))}")
    # forget anything taught earlier, so the swipe predictions come from the pre-trained 14-gesture model
    b.send("RESET"); t0 = time.time()
    while time.time() - t0 < 60 and not any(s.startswith("PLAN") for s in drain(q)):
        time.sleep(0.2)
    print("  board reset to the pre-trained model")
    print("\n  Hold the board EXACTLY the way you will hold it in the demo (chips facing the ceiling).")
    usb = input("  Which way does the USB cable point?  w = towards your wrist / body,  f = forward, away from you,"
                "  o = other : ").strip().lower() or "?"

    b.send("STREAM 1")
    input("\n  STEP 1: hold the board still in that position. Press Enter and keep still for 3 s...")
    drain(q); x, _ = collect(q, 3.0)
    if len(x) < 100:
        raise SystemExit(f"only {len(x)} IMU samples - is the board streaming?")
    rest_acc, bias = x[:, 1:4].mean(0), x[:, 4:7].mean(0)
    print(f"  at rest: acc {np.round(rest_acc, 2)} g, gyro offset {np.round(bias, 1)} deg/s")

    print(f"\n  STEP 2: swipes, {a.reps} rounds of right / left / up / down. After 3..2..1 GO do ONE smooth swipe,")
    print("  then hold still. Keep the chips facing the ceiling and do not rotate the board on purpose.")
    input("  Press Enter to start...")
    recs = []
    for r in range(a.reps):
        for g in SEQ:
            print(f"\n  [{len(recs) + 1}/{a.reps * len(SEQ)}] {g.upper()}: {HOW[g]}")
            time.sleep(1.0); drain(q)
            for c in "321":
                print(f"  {c}..", end="", flush=True); time.sleep(0.5)
            print("  GO!", flush=True)
            x, preds = collect(q, 2.8)
            f = features(x, rest_acc, bias) if len(x) > 50 else None
            if f is None:
                print("     (no clear motion recorded - skipped)")
                continue
            f.update(target=g, pred=preds[0] if preds else None)
            recs.append(f)
            print(f"     model said: {f['pred'] or '(nothing detected)'}")
    b.send("STREAM 0"); time.sleep(0.3)

    # ---------------------------------------------------------------- derive the map from the motion
    L = {g: np.array([r["lobe"] for r in recs if r["target"] == g]) for g in SEQ}
    G = {g: np.array([r["gyro"] for r in recs if r["target"] == g]) for g in SEQ}
    if any(len(L[g]) == 0 for g in SEQ):
        raise SystemExit("need at least one good recording of each swipe")
    up_i, up_s = signed_axis(rest_acc)                                     # gravity reads +1 g on the UP axis
    rl = L["swipe_right"].mean(0) - L["swipe_left"].mean(0)
    right_i, right_s = signed_axis(rl, exclude=[up_i])
    ud = L["swipe_up"].mean(0) - L["swipe_down"].mean(0)
    e_up = np.zeros(3); e_up[up_i] = up_s
    e_right = np.zeros(3); e_right[right_i] = right_s
    # sensor handedness from the 2026-11-21 poses: right=+x, back=+y, up=+z  =>  back = up x right (numpy cross)
    e_back = np.cross(e_up, e_right)
    back_i = int(np.argmax(np.abs(e_back))); back_s = int(np.sign(e_back[back_i]))
    new = [right_s * (right_i + 1), up_s * (up_i + 1), back_s * (back_i + 1),
           up_s * (up_i + 1), right_s * (right_i + 1), -back_s * (back_i + 1)]

    yaw_r = float(G["swipe_right"].mean(0)[up_i] * up_s)
    yaw_l = float(G["swipe_left"].mean(0)[up_i] * up_s)
    pitch_u = float(G["swipe_up"].mean(0)[right_i] * right_s)
    pitch_d = float(G["swipe_down"].mean(0)[right_i] * right_s)
    acc_ud = float(ud[up_i] * up_s)
    margin = abs(rl[right_i]) / (np.sort(np.abs(np.delete(rl, up_i)))[0] + 1e-6)

    print("\n" + "=" * 72 + "\n  RESULT\n" + "=" * 72)
    print(f"  USB cable: {dict(w='towards wrist', f='forward', o='other').get(usb, usb)}")
    print(f"  UP    = board {'+' if up_s > 0 else '-'}{AX[up_i]}   (gravity {rest_acc[up_i]:+.2f} g)")
    print(f"  RIGHT = board {'+' if right_s > 0 else '-'}{AX[right_i]}   (right-minus-left acceleration {rl[right_i]:+.2f} g,"
          f" {margin:.1f}x the other horizontal axis)")
    print(f"  BACK  = board {'+' if back_s > 0 else '-'}{AX[back_i]}   (from the sensor's handedness)")
    print("\n  checks against the 6DMG data (dataset: swipe_right yaw -2.6, swipe_left +2.9, swipe_up pitch +2.4 rad/s):")
    ok = lambda c: "OK" if c else "MISMATCH"   # noqa: E731
    print(f"    up-minus-down acceleration on UP     {acc_ud:+.2f} g      {ok(acc_ud > 0)}")
    print(f"    yaw   swipe_right {np.radians(yaw_r):+.2f} rad/s   (want < 0)  {ok(yaw_r < 0)}")
    print(f"    yaw   swipe_left  {np.radians(yaw_l):+.2f} rad/s   (want > 0)  {ok(yaw_l > 0)}")
    print(f"    pitch swipe_up    {np.radians(pitch_u):+.2f} rad/s   (want > 0)  {ok(pitch_u > 0)}")
    print(f"    pitch swipe_down  {np.radians(pitch_d):+.2f} rad/s   (want < 0)  {ok(pitch_d < 0)}")
    print("    (small gyro values only mean you moved without turning the wrist; the sign is what matters)")
    preds = [(r["target"], r["pred"]) for r in recs]
    nc = sum(p == t for t, p in preds)
    print(f"\n  model predictions with the CURRENT map: {nc}/{len(preds)} correct")
    for t, p in preds:
        print(f"    {t:12s} -> {p}")
    same = list(map(int, cur)) == new
    print(f"\n  map on the board : AXIS {' '.join(map(str, cur))}")
    print(f"  map from motion  : AXIS {' '.join(map(str, new))}   -> {'SAME, the map is right for this hold' if same else 'DIFFERENT'}")
    out = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), usb=usb, current=cur, derived=new, same=same,
               rest_acc=rest_acc.tolist(), gyro_offset_dps=bias.tolist(), right_minus_left=rl.tolist(),
               up_minus_down=ud.tolist(), yaw_right_dps=yaw_r, yaw_left_dps=yaw_l, pitch_up_dps=pitch_u,
               pitch_down_dps=pitch_d, predictions=preds,
               recs=[dict(target=r["target"], pred=r["pred"], lobe=r["lobe"].tolist(), gyro=r["gyro"].tolist())
                     for r in recs])
    if not same and a.apply:
        b.send("AXIS " + " ".join(map(str, new))); time.sleep(0.5)
        print(f"\n  sent AXIS {' '.join(map(str, new))} to the board (lasts until power-off/re-upload).")
        out["applied"] = True
    f = RESULTS / f"b1_axis_live_{tag}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"  saved {f}")
    stop.set(); time.sleep(0.3); b.close(); log.close()
    input("\n  Press Enter to close.")


if __name__ == "__main__":
    main()
