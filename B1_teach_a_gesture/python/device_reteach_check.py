"""Board check for re-teaching a gesture the model already knows (host and board must agree).

Same recorded inputs to the Nano (TEACHX/TRAIN over serial) and to the PC build of the same C learner:
  1. the six new gestures from visitor C1 (the usual protocol),
  2. then three ORIGINAL gestures re-taught with another visitor's (C2) examples.
Re-teaching a known class moves its head row halfway to the imprinted row and replaces that class's replay
entries with the 5 new examples. The script checks the replay counts, the losses and the prediction agreement
on recorded test inputs.

    python device_reteach_check.py            # ~6 min (9 trainings of ~37 s on the board)
Writes results/b1_device_reteach_<time>.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import b1sim
import data6dmg as D
from b1_serial import Board
from protocol import metrics, preprocessed_all

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
CFG = dict(split=3, bits=4, policy=2, evict=1, steps=60, lr=0.0003, b_new=4, b_rep=12, aug=1, imprint=1, seed=1234,
           imprint_margin=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--reteach", default="0,2,5", help="base classes to re-teach")
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--margin", type=float, default=0.0, help="imprint start-bias margin")
    a = ap.parse_args()
    re_cls = [int(c) for c in a.reteach.split(",")]
    CFG["imprint_margin"] = a.margin

    d = D.load()
    L = b1sim.Learner((HERE.parent / "models" / "wide_qat" / "model_blob.bin").read_bytes())
    Xq = preprocessed_all(L, d, "wide_qat")
    b = Board(a.port)
    b.send("CANCEL")
    budget = b.info()["budget"]
    plan = b.configure(split=CFG["split"], bits=CFG["bits"], policy=CFG["policy"], evict=CFG["evict"],
                       steps=CFG["steps"], bnew=CFG["b_new"], brep=CFG["b_rep"], aug=CFG["aug"],
                       imprint=CFG["imprint"], lr=CFG["lr"], mom=0.9, seed=CFG["seed"], cap=0,
                       margin=CFG["imprint_margin"])
    L.configure(b1sim.Learner.default_cfg(**CFG), budget)
    print("board plan", plan)

    rows = []
    for c, who in [(c, "C1") for c in D.TAUGHT_ORDER] + [(c, "C2") for c in re_cls]:
        Xt = Xq[D.teach_indices(d, who, c)]
        before = L.lib.h_count_class(c)
        dev = b.teach_injected(c, Xt)
        host = L.teach(c, Xt)
        row = dict(cls=c, name=D.GESTURES[c], from_visitor=who, reteach=c < D.N_BASE, host_entries_before=before,
                   dev_entries=int(dev["cls_entries"]), host_entries=L.lib.h_count_class(c),
                   dev_buffer=int(dev["buffer"]), host_buffer=L.mem()["filled"],
                   dev_loss=float(dev["loss"]), host_loss=host["last_loss"], dev_train_ms=float(dev["total_ms"]))
        rows.append(row)
        print(f"{'re-taught' if row['reteach'] else 'taught   '} {row['name']:15s} entries {before}->"
              f"dev {row['dev_entries']} host {row['host_entries']}  buffer dev {row['dev_buffer']} host "
              f"{row['host_buffer']}  loss dev {row['dev_loss']:.4f} host {row['host_loss']:.4f}  "
              f"{row['dev_train_ms'] / 1000:.1f} s")

    test = D.test_indices(d, "C1")
    test = np.array([i for i in test if d["user"][i] != "C2"])
    test = np.random.default_rng(0).choice(test, min(a.n_test, len(test)), replace=False)
    host_pred = L.predict_batch(Xq[test])
    dev_pred = np.array([b.predict(Xq[i])[0] for i in test])
    out = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), cfg=CFG, budget=budget, device_plan=plan, rows=rows,
               n_test=len(test), pred_agreement=float((dev_pred == host_pred).mean()),
               device_metrics=metrics(dev_pred, d["y"][test]), host_metrics=metrics(host_pred, d["y"][test]),
               mem_after=b.mem()[0])
    print("prediction agreement board vs PC", out["pred_agreement"],
          " balanced acc board", round(out["device_metrics"]["balanced_acc"], 4))
    RESULTS.mkdir(exist_ok=True)
    f = RESULTS / f"b1_device_reteach_m{a.margin:g}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    f.write_text(json.dumps(out, indent=2))
    print("saved", f)
    b.close()


if __name__ == "__main__":
    main()
