"""Run the B1 teaching protocol ON THE BOARD by streaming one visitor's recordings
over serial (the brief's fallback path, and the device spot-check of host sweeps).

The board receives the 5 teaching examples per new gesture, trains itself, and is
then tested on visitor recordings. The same configuration is run through the host
DLL; the script reports host/device prediction agreement and device timings.

    python device_protocol.py --visitor C1 --split 3 --bits 8 --n-test 200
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
from protocol import add_cfg_args, cfg_from_args, metrics, preprocessed_all

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"


def main():
    ap = argparse.ArgumentParser()
    add_cfg_args(ap)
    # the host learner must load the model compiled into the firmware; lr = firmware default and host sweeps (3e-4)
    ap.set_defaults(model="wide_qat", lr=0.0003)
    ap.add_argument("--port", default=None)
    ap.add_argument("--visitor", default="C1")
    ap.add_argument("--n-test", type=int, default=200, help="0 = all remaining visitor recordings")
    a = ap.parse_args()

    d = D.load()
    L = b1sim.Learner((HERE.parent / "models" / a.model / "model_blob.bin").read_bytes())
    Xq = preprocessed_all(L, d, a.model)
    cfg = cfg_from_args(a)

    b = Board(a.port)
    info = b.info()
    if info["budget"] != a.budget:
        print(f"NOTE: board budget {info['budget']} != --budget {a.budget}; using the board's for the host run")
        a.budget = info["budget"]
    plan = b.configure(split=a.split, bits=a.bits, policy=a.policy, evict=a.evict, steps=a.steps, bnew=a.b_new,
                       brep=a.b_rep, aug=a.aug, imprint=a.imprint, lr=a.lr, mom=a.momentum, seed=a.seed, cap=a.cap_limit,
                       margin=a.imprint_margin)
    rc, host_plan = L.configure(cfg, a.budget)
    print("device plan", plan)
    print("host plan  ", host_plan)

    train_dev, train_host = [], []
    for c in D.TAUGHT_ORDER:
        Xt = Xq[D.teach_indices(d, a.visitor, c)]
        st = b.teach_injected(c, Xt)
        train_dev.append(st)
        train_host.append(L.teach(c, Xt))
        print(f"taught {D.GESTURES[c]:15s} device {float(st['total_ms']):8.1f} ms  loss dev {st['loss']} host {train_host[-1]['last_loss']:.4f}")

    test = D.test_indices(d, a.visitor)
    if a.n_test:
        test = np.random.default_rng(0).choice(test, min(a.n_test, len(test)), replace=False)
    y = d["y"][test]
    host_pred = L.predict_batch(Xq[test])
    dev_pred, lat = [], []
    for k, i in enumerate(test):
        p, us, _ = b.predict(Xq[i])
        dev_pred.append(p); lat.append(us)
        if (k + 1) % 50 == 0:
            print(f"  tested {k + 1}/{len(test)}")
    dev_pred = np.array(dev_pred)
    md, mh = metrics(dev_pred, y), metrics(host_pred, y)
    out = dict(visitor=a.visitor, cfg=cfg.as_dict(), budget=a.budget, device_plan=plan, host_plan=host_plan,
               device_metrics=md, host_metrics=mh, pred_agreement=float((dev_pred == host_pred).mean()),
               device_infer_us_mean=float(np.mean(lat)), device_train=train_dev,
               mem_after=b.mem()[0], n_test=len(test))
    print(json.dumps({k: out[k] for k in ["pred_agreement", "device_infer_us_mean"]}, indent=1))
    print("device balanced", md["balanced_acc"], "host balanced", mh["balanced_acc"])
    RESULTS.mkdir(exist_ok=True)
    f = RESULTS / f"b1_device_protocol_{a.visitor}_s{a.split}_b{a.bits}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    f.write_text(json.dumps(out, indent=2))
    print("saved", f)


if __name__ == "__main__":
    main()
