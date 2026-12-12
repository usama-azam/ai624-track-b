"""Per-gesture reference signals from 6DMG for live comparison (match_live.py).

For every base gesture: the motion segment of each pre-training recording (same energy rule as the live
side), rest acceleration removed, resampled to 64 steps -> the mean is the template. Also saves per-channel
scales and the dataset's own score distribution, measured on the 7 visitors, so live scores can be judged.
    python build_templates.py      -> ../models/b1_templates.npz
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import data6dmg as D

T = 64
OUT = Path(__file__).resolve().parent.parent / "models" / "b1_templates.npz"


def segment(x: np.ndarray, info: bool = False):
    """x: [n,6] acc(g) + gyro(rad/s) in 6DMG axes -> motion part, rest acc removed, resampled to [T,6]"""
    a = x[:, :3] - x[:3, :3].mean(0)
    e = np.linalg.norm(a, axis=1) + np.linalg.norm(x[:, 3:], axis=1) / 3.0
    idx = np.where(e > 0.25 * e.max())[0]
    s, t = (idx[0], idx[-1] + 1) if len(idx) > 3 else (0, len(x))
    s, t = max(0, s - 3), min(len(x), t + 3)
    y = np.concatenate([a[s:t], x[s:t, 3:]], 1)
    u = np.linspace(0, len(y) - 1, T)
    r = np.stack([np.interp(u, np.arange(len(y)), y[:, k]) for k in range(6)], 1)
    if info:   # motion length in samples and peak dynamic acceleration (g)
        return r, t - s, float(np.linalg.norm(a[s:t], axis=1).max())
    return r


def score(seg: np.ndarray, tpl: np.ndarray, scale: np.ndarray) -> float:
    a = (seg / scale).ravel(); b = (tpl / scale).ravel()
    a = a - a.mean(); b = b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
    d = D.load()
    segs = np.array([segment(D.seq(d, i)) for i in range(len(d["y"]))])
    base = d["y"] < D.N_BASE
    pre = np.isin(d["user"], D.PRETRAIN) & base
    vis = np.isin(d["user"], D.VISITORS) & base
    scale = segs[pre].reshape(-1, 6).std(0)
    tpl = np.stack([segs[pre & (d["y"] == g)].mean(0) for g in range(D.N_BASE)])
    S = np.array([[score(s, tpl[g], scale) for g in range(D.N_BASE)] for s in segs[vis]])
    yv = d["y"][vis]
    acc = (S.argmax(1) == yv).mean()
    own = S[np.arange(len(yv)), yv]
    print(f"nearest-template accuracy on visitors: {acc:.3f}  (n={len(yv)})")
    print("score with the correct template: p10 %.2f  p25 %.2f  median %.2f" % tuple(np.percentile(own, [10, 25, 50])))
    for g in range(D.N_BASE):
        m = yv == g
        print(f"  {D.GESTURES[g]:16s} median own score {np.median(own[m]):.2f}   nearest-template acc {(S[m].argmax(1) == g).mean():.2f}")
    st = [segment(D.seq(d, i), info=True) for i in np.where(pre)[0]]
    ypre = d["y"][pre]
    dur = np.array([x[1] / 60.0 for x in st]); peak = np.array([x[2] for x in st])
    med_dur = np.array([np.median(dur[ypre == g]) for g in range(D.N_BASE)])
    med_peak = np.array([np.median(peak[ypre == g]) for g in range(D.N_BASE)])
    for g in range(D.N_BASE):
        print(f"  {D.GESTURES[g]:16s} typical motion {med_dur[g]:.2f} s, peak acceleration {med_peak[g]:.2f} g")
    np.savez(OUT, med_dur=med_dur, med_peak=med_peak, tpl=tpl.astype(np.float32), scale=scale.astype(np.float32), names=np.array(D.GESTURES[:D.N_BASE]),
             own_p25=np.percentile(own, 25), own_med=np.median(own),
             per_gesture_med=np.array([np.median(own[yv == g]) for g in range(D.N_BASE)]))
    print("saved", OUT)


if __name__ == "__main__":
    main()
