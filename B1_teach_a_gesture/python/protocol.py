"""B1 evaluation protocol, run through the firmware learner compiled for the host.

For each of the 7 visitors: reset to the pre-trained model, teach the six new
gestures in the fixed order with that visitor's 5 examples each, then test on every
remaining visitor recording over all 20 gestures. Reports mean and spread.

    python protocol.py --split 5 --bits 8 --policy 2 --budget 98304
    python protocol.py --sweep tag  (see experiments.py for the full sweeps)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import b1sim
import data6dmg as D

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
TWIST_CW, TWIST_CCW = 18, 19


def preprocessed_all(L: b1sim.Learner, d: dict, model_name: str) -> np.ndarray:
    cache = HERE.parent / "models" / model_name / "Xq_all.npy"
    if cache.exists():
        return np.load(cache)
    Xq = np.stack([L.preprocess(D.seq(d, i)) for i in range(len(d["y"]))])
    np.save(cache, Xq)
    return Xq


def metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    old = y < D.N_BASE
    new = ~old
    m = dict(old_acc=float((pred[old] == y[old]).mean()) if old.any() else float("nan"),
             taught_acc=float((pred[new] == y[new]).mean()) if new.any() else float("nan"))
    m["balanced_acc"] = 0.5 * (m["old_acc"] + m["taught_acc"]) if new.any() else m["old_acc"]
    tw = (y == TWIST_CW) | (y == TWIST_CCW)
    if tw.any():
        mirror = ((y == TWIST_CW) & (pred == TWIST_CCW)) | ((y == TWIST_CCW) & (pred == TWIST_CW))
        m["twist_mirror_confusion"] = float(mirror[tw].mean())
    per_cls = {}
    for c in np.unique(y):
        per_cls[D.GESTURES[c]] = float((pred[y == c] == c).mean())
    m["per_class"] = per_cls
    return m


def run_visitor(L: b1sim.Learner, d: dict, Xq: np.ndarray, visitor: str, cfg, budget: int) -> dict | None:
    rc, mem = L.configure(cfg, budget)
    if rc != 0:
        return dict(error=rc, mem=mem)
    test = D.test_indices(d, visitor)
    y = d["y"][test]
    steps, train_stats = [], []
    known = list(range(D.N_BASE))
    for c in D.TAUGHT_ORDER:
        st = L.teach(c, Xq[D.teach_indices(d, visitor, c)])
        train_stats.append(st)
        known.append(c)
        sel = np.isin(y, known)
        p = L.predict_batch(Xq[test[sel]])
        mm = metrics(p, y[sel]); mm.pop("per_class")
        mm["after"] = D.GESTURES[c]
        steps.append(mm)
    final = metrics(L.predict_batch(Xq[test]), y)
    final["steps"] = steps
    final["train_stats"] = train_stats
    final["mem"] = L.mem()
    return final


def run_protocol(model_name: str, cfg, budget: int, visitors=None, verbose=True) -> dict:
    d = D.load()
    blob = (HERE.parent / "models" / model_name / "model_blob.bin").read_bytes()
    L = b1sim.Learner(blob)
    Xq = preprocessed_all(L, d, model_name)
    visitors = visitors or D.VISITORS
    t0 = time.time()
    per = {}
    for v in visitors:
        r = run_visitor(L, d, Xq, v, cfg, budget)
        if r is None or "error" in r:
            return dict(model=model_name, cfg=cfg.as_dict(), budget=budget, fits=False, mem=r["mem"])
        per[v] = r
        if verbose:
            print(f"  {v}: balanced {r['balanced_acc']:.3f} old {r['old_acc']:.3f} taught {r['taught_acc']:.3f}")
    keys = ["balanced_acc", "old_acc", "taught_acc", "twist_mirror_confusion"]
    summary = {k: dict(mean=float(np.mean([per[v][k] for v in per])), std=float(np.std([per[v][k] for v in per])))
               for k in keys}
    # accuracy curve after each taught gesture (mean over visitors)
    curve = []
    for s in range(len(D.TAUGHT_ORDER)):
        curve.append({k: float(np.mean([per[v]["steps"][s][k] for v in per])) for k in ["balanced_acc", "old_acc", "taught_acc"]}
                     | {"after": D.GESTURES[D.TAUGHT_ORDER[s]]})
    first = per[visitors[0]]
    out = dict(model=model_name, cfg=cfg.as_dict(), budget=budget, fits=True, summary=summary, curve=curve,
               mem=first["mem"], per_visitor={v: {k: per[v][k] for k in keys + ["per_class"]} for v in per},
               host_seconds=round(time.time() - t0, 1))
    return out


def cfg_from_args(a) -> b1sim.Cfg:
    return b1sim.Learner.default_cfg(split=a.split, bits=a.bits, policy=a.policy, evict=a.evict, steps=a.steps,
                                     b_new=a.b_new, b_rep=a.b_rep, aug=a.aug, imprint=a.imprint, lr=a.lr,
                                     momentum=a.momentum, seed=a.seed, cap_limit=a.cap_limit,
                                     imprint_margin=a.imprint_margin)


def add_cfg_args(ap):
    ap.add_argument("--model", default="wide")
    ap.add_argument("--budget", type=int, default=175104)
    ap.add_argument("--split", type=int, default=5)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--policy", type=int, default=2)
    ap.add_argument("--evict", type=int, default=1)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--b-new", dest="b_new", type=int, default=4)
    ap.add_argument("--b-rep", dest="b_rep", type=int, default=12)
    ap.add_argument("--aug", type=int, default=1)
    ap.add_argument("--imprint", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--cap-limit", dest="cap_limit", type=int, default=0)
    ap.add_argument("--imprint-margin", dest="imprint_margin", type=float, default=0.0)


def main():
    ap = argparse.ArgumentParser()
    add_cfg_args(ap)
    ap.add_argument("--tag", default="manual")
    a = ap.parse_args()
    cfg = cfg_from_args(a)
    r = run_protocol(a.model, cfg, a.budget)
    r["tag"] = a.tag
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "b1_runs.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")
    if r["fits"]:
        s = r["summary"]
        print(f"balanced {s['balanced_acc']['mean']:.3f}±{s['balanced_acc']['std']:.3f}  "
              f"old {s['old_acc']['mean']:.3f}  taught {s['taught_acc']['mean']:.3f}  "
              f"twist-mirror {s['twist_mirror_confusion']['mean']:.3f}  cap {r['mem']['capacity']}")
    else:
        print("does not fit:", r["mem"])


if __name__ == "__main__":
    main()
