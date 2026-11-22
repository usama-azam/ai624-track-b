"""Map the Nano's LSM9DS1 axes to the 6DMG (Wii Remote) convention, by measurement.

You perform four base gestures a few times each while the board streams raw IMU
samples. For every signed axis permutation (48 for acc, 48 for gyro) we resample the
recordings exactly like the firmware and correlate them with the 6DMG class-mean
waveforms; the best permutation is the axis map. It also reports segmentation
misses / false triggers for the live check of Task 1.

Hold the board like a remote: USB cable towards you, components facing up.

    python calibrate_axes.py            # interactive
    python calibrate_axes.py --reps 4
Prints an AXIS command (and sends it to the board with --apply).
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

import data6dmg as D
from b1_serial import Board

HERE = Path(__file__).resolve().parent
GESTS = [0, 2, 8, 18]       # swipe_right, swipe_up, poke_right, twist_cw
WINDOW_S = 3.0


def templates(T: int = 64) -> dict[int, np.ndarray]:
    from train_base import resampled_all
    d = D.load()
    X = resampled_all(d, T)
    return {g: X[np.isin(d["user"], D.PRETRAIN) & (d["y"] == g)].mean(0) for g in GESTS}


def record(b: Board, reps: int) -> list[tuple[int, np.ndarray]]:
    b.cmd("LIVE 0", "OK"); b.cmd("STREAM 1", "OK")
    recs = []
    for g in GESTS:
        for r in range(reps):
            input(f"\n[{D.GESTURES[g]}] rep {r + 1}/{reps}: press Enter, then perform it within {WINDOW_S:.0f}s ...")
            b.ser.reset_input_buffer()
            rows, end = [], time.time() + WINDOW_S
            while time.time() < end:
                s = b.readline(0.2)
                if s and s.startswith("I "):
                    rows.append([float(v) for v in s.split()[2:8]])
            recs.append((g, np.array(rows, np.float32)))
            print(f"  got {len(rows)} samples")
    b.cmd("STREAM 0", "OK"); b.cmd("LIVE 1", "OK")
    return recs


def segment(raw: np.ndarray, on=1.2, off=0.6, on_cnt=3, off_cnt=15) -> list[tuple[int, int]]:
    gyro = np.linalg.norm(raw[:, 3:6] * np.pi / 180, axis=1)
    accn = np.linalg.norm(raw[:, :3], axis=1)
    e = gyro + 2 * np.abs(accn - 1)
    segs, state, run, start = [], 0, 0, 0
    for i, v in enumerate(e):
        if state == 0:
            run = run + 1 if v > on else 0
            if run >= on_cnt:
                state, start, run = 1, max(0, i - on_cnt - 8), 0
        else:
            run = run + 1 if v < off else 0
            if run >= off_cnt:
                segs.append((start, i - off_cnt)); state, run = 0, 0
    return segs


def apply_map(raw: np.ndarray, amap, gmap) -> np.ndarray:
    out = np.zeros_like(raw)
    for i in range(3):
        out[:, i] = np.sign(amap[i]) * raw[:, abs(amap[i]) - 1]
        out[:, 3 + i] = np.sign(gmap[i]) * raw[:, 3 + abs(gmap[i]) - 1] * np.pi / 180
    return out


def resample(x: np.ndarray, T=64) -> np.ndarray:
    src = np.linspace(0, len(x) - 1, T)
    return np.stack([np.interp(src, np.arange(len(x)), x[:, c]) for c in range(x.shape[1])])


def signed_perms():
    for p in itertools.permutations([1, 2, 3]):
        for s in itertools.product([1, -1], repeat=3):
            yield tuple(pi * si for pi, si in zip(p, s))


def solve(recs, tmpl) -> tuple[tuple, tuple, dict]:
    segs = []
    report = dict(windows=len(recs), missed=0, false_triggers=0)
    for g, raw in recs:
        ss = segment(raw)
        if not ss:
            report["missed"] += 1; continue
        report["false_triggers"] += len(ss) - 1
        a, bnd = max(ss, key=lambda s: s[1] - s[0])
        segs.append((g, raw[a:bnd + 1]))
    best = {}
    for part, sl in (("acc", slice(0, 3)), ("gyro", slice(3, 6))):
        scores = []
        for perm in signed_perms():
            amap = perm if part == "acc" else (1, 2, 3)
            gmap = perm if part == "gyro" else (1, 2, 3)
            sc = []
            for g, seg in segs:
                x = resample(apply_map(seg, amap, gmap))[sl]
                t = tmpl[g][sl]
                for c in range(3):
                    if x[c].std() > 1e-6 and t[c].std() > 1e-6:
                        sc.append(np.corrcoef(x[c], t[c])[0, 1])
            scores.append((float(np.mean(sc)) if sc else -1, perm))
        scores.sort(reverse=True)
        best[part] = scores[0][1]
        report[f"{part}_top3"] = [(round(s, 3), p) for s, p in scores[:3]]
    return best["acc"], best["gyro"], report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    tmpl = templates()
    b = Board(a.port)
    print("Hold the board like a remote (USB towards you, components up).")
    recs = record(b, a.reps)
    amap, gmap, report = solve(recs, tmpl)
    cmd = "AXIS " + " ".join(str(v) for v in list(amap) + list(gmap))
    print(json.dumps(report, indent=1))
    print("\nAxis map:", cmd)
    print(f"config.h:  #define AXIS_ACC_DEFAULT {{ {', '.join(map(str, amap))} }}")
    print(f"           #define AXIS_GYRO_DEFAULT {{ {', '.join(map(str, gmap))} }}")
    out = HERE.parent / "results"; out.mkdir(exist_ok=True)
    np.savez(out / f"b1_calib_{time.strftime('%Y%m%d_%H%M%S')}.npz", *[r for _, r in recs], labels=[g for g, _ in recs])
    (out / "b1_axis_map.json").write_text(json.dumps(dict(acc=amap, gyro=gmap, report=report), indent=2))
    if a.apply:
        print(b.cmd(cmd, "OK"))


if __name__ == "__main__":
    main()
