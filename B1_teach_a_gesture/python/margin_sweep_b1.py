"""Sweep the imprint start-bias margin on recorded 6DMG visitors (PC build of the firmware learner).

The live run of 2026-12-05 (results/b1_live_reteach14_demo_20261205.md) gave 6 of 14 original gestures the label of
the gesture taught last. With imprint, a new class's bias starts tied with the best old class at its own examples'
mean embedding. `imprint_margin` m starts it m * (best - mean old logit) lower.

Two scenarios per visitor, deployed learner (conv3, 4-bit, lr 0.0003, 175,104 B):
  A  standard protocol: teach the six new gestures (5 examples each), test on all visitor recordings
  B  like the live run: first re-teach all 14 originals with the visitor's own 5 examples, then the six new ones;
     test on that visitor's remaining recordings
"last" = share of test examples of other gestures that get the label of the gesture taught last (twist_ccw).

    python margin_sweep_b1.py            # ~10 min
Writes results/b1_margin_sweep.json and results/b1_margin_sweep.md
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import b1sim
import data6dmg as D
from protocol import metrics, preprocessed_all

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
MARGINS = [0.0, 0.25, 0.5, 1.0, 2.0]
BASE = dict(split=3, bits=4, policy=2, evict=1, steps=60, lr=0.0003, b_new=4, b_rep=12, aug=1, imprint=1, seed=1234)
LAST = D.TAUGHT_ORDER[-1]


def run(L, d, Xq, visitor, margin, scenario):
    L.configure(b1sim.Learner.default_cfg(**BASE, imprint_margin=margin), 175104)
    used = set()
    order = (list(range(D.N_BASE)) if scenario == "B" else []) + list(D.TAUGHT_ORDER)
    for c in order:
        ti = D.teach_indices(d, visitor, c)
        used.update(ti.tolist())
        L.teach(c, Xq[ti])
    if scenario == "A":
        test = D.test_indices(d, visitor)
    else:
        test = np.array([i for i in np.where(d["user"] == visitor)[0] if i not in used], np.int64)
    y = d["y"][test]
    p = L.predict_batch(Xq[test])
    m = metrics(p, y); m.pop("per_class")
    m["last"] = float((p[y != LAST] == LAST).mean())
    return m


def main():
    d = D.load()
    L = b1sim.Learner((HERE.parent / "models" / "wide_qat" / "model_blob.bin").read_bytes())
    Xq = preprocessed_all(L, d, "wide_qat")
    out, t0 = {}, time.time()
    keys = ["balanced_acc", "old_acc", "taught_acc", "twist_mirror_confusion", "last"]
    for sc in ["A", "B"]:
        for mg in MARGINS:
            per = {v: run(L, d, Xq, v, mg, sc) for v in D.VISITORS}
            s = {k: (float(np.mean([per[v][k] for v in per])), float(np.std([per[v][k] for v in per]))) for k in keys}
            out[f"{sc}_{mg}"] = dict(scenario=sc, margin=mg, summary=s, per_visitor=per)
            print(f"{sc} margin {mg:4.2f}: " + "  ".join(f"{k} {s[k][0]:.3f}±{s[k][1]:.3f}" for k in keys)
                  + f"   ({time.time() - t0:.0f} s)", flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "b1_margin_sweep.json").write_text(json.dumps(out, indent=1))
    lines = ["# Imprint start-bias margin sweep (recorded visitors, PC build of the firmware learner)", "",
             f"`python margin_sweep_b1.py`, {time.strftime('%Y-%m-%d')}, 7 visitors, mean ± std. "
             "A = standard protocol (6 new gestures); B = all 14 originals re-taught from 5 examples, then the 6 new "
             "ones. \"last\" = share of other gestures' test examples labelled twist_ccw, the gesture taught last.", "",
             "| scenario | margin | balanced | old | taught | twist mirror | last |", "|---|---|---|---|---|---|---|"]
    for r in out.values():
        s = r["summary"]
        lines.append(f"| {r['scenario']} | {r['margin']} | " + " | ".join(f"{s[k][0]:.3f} ± {s[k][1]:.3f}" for k in keys) + " |")
    (RESULTS / "b1_margin_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", RESULTS / "b1_margin_sweep.md")


if __name__ == "__main__":
    main()
