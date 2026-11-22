"""IMU axis map (and gyro bias) from four held poses, with a check after every pose.

Replaces the gesture-correlation method of calibrate_axes.py, whose candidate maps scored 0.09-0.17 and were
practically tied. The 6DMG convention, read off the dataset itself (static parts of pre-train gestures):
  remote level, pointing forward   gravity on +ay                -> ay = up
  nose up (swipe_up / poke_up)     gravity moves to -az           -> az = -(board axis pointing up when nose is up)
  clockwise twist (twist_cw)       gravity moves to -ax           -> ax = -(board axis pointing up after a cw twist)
  gyro: turning right -> yaw < 0, nose up -> pitch > 0, cw twist -> roll > 0
The LSM9DS1 accelerometer and gyroscope share one axis frame; the integrated (bias-corrected) gyro of every move
must agree with the accelerometer answer. Each pose is checked right away and repeated until it is right.

START POSITION for every step: hold the board like a TV remote, level, chips facing the ceiling,
USB cable towards your wrist, the other end pointing straight ahead.

    python calibrate_axes_static.py --apply
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from b1_serial import Board

HERE = Path(__file__).resolve().parent
WINDOW_S = 4.0
STILL_DPS = 25.0      # bias-corrected gyro magnitude that counts as "held still"
STEPS = {
    "flat": "Stay in the START POSITION and keep completely still",
    "nose_up": "From START, tilt the front end UP until it points at the ceiling (chips end up facing YOU), then hold still",
    "twist_cw": "From START, turn your wrist CLOCKWISE ONCE by 90 deg like a key (chips end up facing your RIGHT), "
                "then hold still - do not twist back and forth",
    "turn_right": "From START, keep it level (chips up) and swing the front end to point at the wall on your RIGHT, "
                  "then hold still",
}
AX = "xyz"


def trapz(y, x):
    f = getattr(np, "trapezoid", None) or np.trapz
    return f(y, x, axis=0)


def record(b: Board, step: str) -> np.ndarray:
    input(f"\n>> {step.upper()}: {STEPS[step]}.\n   Get into the START POSITION, press Enter, move within ~2 s, "
          f"then hold still until 'got' appears ...")
    b.ser.reset_input_buffer()
    rows, end = [], time.time() + WINDOW_S
    while time.time() < end:
        s = b.readline(0.2)
        if s and s.startswith("I "):
            p = s.split()
            if len(p) == 8:
                rows.append([float(v) for v in p[1:8]])
    x = np.array(rows, np.float64)
    print(f"   got {len(x)} samples")
    return x


def describe(acc, up=None) -> str:
    i = int(np.argmax(np.abs(acc)))
    if up is not None and i == up[0]:
        return "chips facing the ceiling" if np.sign(acc[i]) == up[1] else "UPSIDE DOWN (chips facing the floor)"
    return f"gravity on board {'+' if acc[i] > 0 else '-'}{AX[i]} ({abs(acc[i]):.2f} g)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    b = Board(a.port)
    b.cmd("LIVE 0", "OK"); b.cmd("STREAM 1", "OK")
    print("START POSITION for every step: hold the board like a TV remote, level, chips facing the ceiling,\n"
          "USB cable towards your wrist, the other end pointing straight ahead.")
    rec, res = {}, {}
    try:
        # 1. flat: up axis + gyro bias
        while True:
            x = rec["flat"] = record(b, "flat")
            acc, g = x[:, 1:4], x[:, 4:7]
            m = acc.mean(0); i = int(np.argmax(np.abs(m)))
            if abs(m[i]) > 0.9 and np.abs(g - g.mean(0)).max() < 15:
                bias = g.mean(0); up = (i, int(np.sign(m[i])))
                print(f"   OK: up = board {'+' if up[1] > 0 else '-'}{AX[i]}, gyro bias {np.round(bias, 1)} dps")
                break
            print("   Not still/level enough - try again, resting your elbow helps.")

        def held(x):
            t = (x[:, 0] - x[0, 0]) / 1e6
            tail = t > t[-1] - 0.6
            still = np.linalg.norm(x[tail, 4:7] - bias, axis=1).max() < STILL_DPS
            turned = trapz(x[:, 4:7] - bias, t)
            return x[tail, 1:4].mean(0), still, turned

        # 2. nose up: forward axis
        while True:
            rec["nose_up"] = record(b, "nose_up")
            acc, still, turned = held(rec["nose_up"])
            j = int(np.argmax(np.abs(np.where(np.arange(3) == up[0], 0, acc))))
            if still and abs(acc[up[0]]) < 0.4 and abs(acc[j]) > 0.8:
                fwd = (j, int(np.sign(acc[j]))); res["pitch_turn"] = turned
                print(f"   OK: front = board {'+' if fwd[1] > 0 else '-'}{AX[j]} (turned {np.round(turned, 0)} deg)")
                break
            print(f"   Ended {describe(acc, up)}{'' if still else ', still moving'} - expected the front end pointing "
                  f"at the ceiling with the chips facing you. Try again.")

        # 3. clockwise twist: side axis
        while True:
            rec["twist_cw"] = record(b, "twist_cw")
            acc, still, turned = held(rec["twist_cw"])
            k = 3 - up[0] - fwd[0]
            if still and abs(acc[up[0]]) < 0.4 and abs(acc[fwd[0]]) < 0.4 and abs(acc[k]) > 0.8 \
                    and 45 < abs(turned[fwd[0]]) < 150:
                side = (k, int(np.sign(acc[k]))); res["roll_turn"] = turned
                print(f"   OK: board {'+' if side[1] > 0 else '-'}{AX[k]} points up after the twist "
                      f"(turned {np.round(turned, 0)} deg)")
                break
            print(f"   Ended {describe(acc, up)}{'' if still else ', still moving'}, turned {np.round(turned, 0)} deg - "
                  f"expected ONE 90 deg clockwise turn, board on its edge with chips facing right. Try again.")

        # 4. turn right: yaw sign
        while True:
            rec["turn_right"] = record(b, "turn_right")
            acc, still, turned = held(rec["turn_right"])
            if still and abs(acc[up[0]]) > 0.85 and np.sign(acc[up[0]]) == up[1] and 45 < abs(turned[up[0]]) < 150:
                res["yaw_turn"] = turned
                print(f"   OK: turned {np.round(turned, 0)} deg")
                break
            print(f"   Ended {describe(acc, up)}{'' if still else ', still moving'}, turned {np.round(turned, 0)} deg - "
                  f"expected a level 90 deg turn to the right, chips still up. Try again.")
    finally:
        b.cmd("STREAM 0", "OK"); b.cmd("LIVE 1", "OK")

    sgn = lambda v: int(np.sign(v))
    amap = [-side[1] * (side[0] + 1), up[1] * (up[0] + 1), -fwd[1] * (fwd[0] + 1)]
    gmap = [-sgn(res["yaw_turn"][up[0]]) * (up[0] + 1),      # yaw: turning right reads negative
            sgn(res["pitch_turn"][side[0]]) * (side[0] + 1),  # pitch: nose up positive
            sgn(res["roll_turn"][fwd[0]]) * (fwd[0] + 1)]     # roll: cw twist positive
    pitch_on_side = int(np.argmax(np.abs(res["pitch_turn"]))) == side[0]
    cmd = "AXIS " + " ".join(map(str, amap + gmap))
    out = dict(acc=amap, gyro=gmap, gyro_bias_dps=np.round(bias, 2).tolist(), pitch_axis_consistent=pitch_on_side,
               turns_deg={k: np.round(v, 1).tolist() for k, v in res.items()})
    print("\n" + json.dumps(out, indent=1))
    print("\nAxis map:", cmd)
    print(f"config.h:  #define AXIS_ACC_DEFAULT  {{ {', '.join(map(str, amap))} }}")
    print(f"           #define AXIS_GYRO_DEFAULT {{ {', '.join(map(str, gmap))} }}")
    print(f"           #define GYRO_BIAS_DPS {{ {', '.join(f'{v:.2f}f' for v in bias)} }}")
    rdir = HERE.parent / "results"; rdir.mkdir(exist_ok=True)
    (rdir / "b1_axis_map_static.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(rdir / "b1_axis_poses.npz", **rec)
    if a.apply:
        print(b.cmd(cmd, "OK"))
    b.close()


if __name__ == "__main__":
    main()
