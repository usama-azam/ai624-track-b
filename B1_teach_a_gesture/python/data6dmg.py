"""6DMG loader and the fixed B1 protocol split.

Raw sequences use the 6DMG MATLAB export (matR = right-handed users):
    channels = [acc.x, acc.y, acc.z (g), w.yaw, w.pitch, w.roll (rad/s)], 60 Hz.
The Nano firmware maps its LSM9DS1 readings into exactly this convention
(see calibrate_axes.py), then both sides use the same C preprocessing.
"""
from __future__ import annotations

import glob
import os
import re
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[2]
MAT_DIR = ROOT / "data" / "raw" / "Motion Gesture" / "mat" / "matR"
CACHE = ROOT / "data" / "processed" / "6dmg_right.npz"

GESTURES = ["swipe_right", "swipe_left", "swipe_up", "swipe_down", "swipe_upright", "swipe_upleft",
            "swipe_downright", "swipe_downleft", "poke_right", "poke_left", "poke_up", "poke_down",
            "v_shape", "x_shape", "circle_hor_cw", "circle_hor_ccw", "circle_ver_cw", "circle_ver_ccw",
            "twist_cw", "twist_ccw"]
N_BASE = 14
TAUGHT_ORDER = [14, 15, 16, 17, 18, 19]        # four circles, twist cw, twist ccw

RIGHT_USERS = ["B1", "B2", "C1", "C2", "D1", "J1", "J2", "J3", "J5", "M1", "M2", "M3", "R2", "S1", "S2",
               "T1", "T2", "U1", "W1", "Y1", "Y3"]
# fixed user-disjoint split: every third user (sorted) is a visitor
VISITORS = RIGHT_USERS[2::3]                     # C1 J1 J5 M3 S2 U1 Y3
PRETRAIN = [u for u in RIGHT_USERS if u not in VISITORS]
VAL_USERS = ["B2", "T2"]                          # held out of PRETRAIN only for model selection
N_TEACH = 5                                       # teaching examples per new gesture (trials 1..5)

_pat = re.compile(r"g(\d\d)_([A-Z]\d)_t(\d\d)\.mat$")


def load(force: bool = False) -> dict:
    """Returns dict with raw (concatenated [N_total,6] float32), offsets, lengths, y, user, trial."""
    if CACHE.exists() and not force:
        d = np.load(CACHE, allow_pickle=False)
        return {k: d[k] for k in d.files}
    files = sorted(glob.glob(str(MAT_DIR / "*.mat")))
    if not files:
        raise FileNotFoundError(f"6DMG mats not found in {MAT_DIR}; see README for download")
    raws, ys, users, trials = [], [], [], []
    for f in files:
        m = _pat.search(os.path.basename(f))
        if not m:
            continue
        g, u, t = int(m.group(1)), m.group(2), int(m.group(3))
        if u not in RIGHT_USERS:
            continue
        gest = sio.loadmat(f)["gest"]
        seq = np.concatenate([gest[8:11], gest[11:14]], 0).T.astype(np.float32)  # [n,6]
        raws.append(seq); ys.append(g); users.append(u); trials.append(t)
    lengths = np.array([len(r) for r in raws], np.int32)
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    out = dict(raw=np.concatenate(raws, 0), offsets=offsets, lengths=lengths,
               y=np.array(ys, np.int32), user=np.array(users), trial=np.array(trials, np.int32))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **out)
    return out


def seq(d: dict, i: int) -> np.ndarray:
    o, n = int(d["offsets"][i]), int(d["lengths"][i])
    return d["raw"][o:o + n]


def teach_indices(d: dict, visitor: str, cls: int) -> np.ndarray:
    """The 5 teaching examples of `cls` from `visitor` (lowest trial numbers)."""
    idx = np.where((d["user"] == visitor) & (d["y"] == cls))[0]
    idx = idx[np.argsort(d["trial"][idx])]
    return idx[:N_TEACH]


def test_indices(d: dict, teach_visitor: str) -> np.ndarray:
    """All visitor recordings over all 20 gestures, minus the teaching examples used."""
    used = set()
    for c in TAUGHT_ORDER:
        used.update(teach_indices(d, teach_visitor, c).tolist())
    idx = np.where(np.isin(d["user"], VISITORS))[0]
    return np.array([i for i in idx if i not in used], np.int64)


if __name__ == "__main__":
    d = load(force=True)
    print("samples", len(d["y"]), "users", len(set(d["user"].tolist())))
    print("visitors", VISITORS)
    print("pretrain", PRETRAIN)
    print("length min/median/max", d["lengths"].min(), int(np.median(d["lengths"])), d["lengths"].max())
    for u in VISITORS:
        print(u, "teach set", [len(teach_indices(d, u, c)) for c in TAUGHT_ORDER])
