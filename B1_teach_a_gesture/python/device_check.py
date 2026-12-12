"""Task 1 device measurements: INFO, SRAM breakdown, per-layer latency, and the
host-vs-device agreement of the int8 baseline on visitor recordings.

    python device_check.py                 # auto-detect port
    python device_check.py --n 200         # number of visitor samples to inject
Writes results/b1_device_check_<timestamp>.json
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
from protocol import preprocessed_all

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--model", default="wide_qat",
                    help="host model to compare with; must be the one compiled into the firmware (wide_qat)")
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()

    b = Board(a.port)
    out = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), port=b.port)
    out["info"] = b.info()
    out["mem"], out["plan"] = b.mem()
    b.send("PROFILE")
    out["profile"] = Board.json_of(b.wait_for("PROFILE", 20))
    print(json.dumps(out, indent=1))

    # host-device agreement on visitor base gestures (int8 baseline path + adapted path)
    d = D.load()
    L = b1sim.Learner((HERE.parent / "models" / a.model / "model_blob.bin").read_bytes())
    Xq = preprocessed_all(L, d, a.model)
    idx = np.where(np.isin(d["user"], D.VISITORS) & (d["y"] < D.N_BASE))[0]
    rng = np.random.default_rng(0)
    idx = rng.choice(idx, min(a.n, len(idx)), replace=False)
    host = L.predict_int8_batch(Xq[idx])
    dev, lat, maxdiff = [], [], 0.0
    for k, i in enumerate(idx):
        p, us, logits = b.predict(Xq[i], baseline=True)
        dev.append(p); lat.append(us)
        maxdiff = max(maxdiff, float(np.abs(np.array(logits) - _host_int8_logits(L, Xq[i])).max()))
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{len(idx)}")
    dev = np.array(dev)
    out["agreement"] = dict(n=len(idx), pred_agreement=float((dev == host).mean()),
                            device_acc=float((dev == d["y"][idx]).mean()), host_acc=float((host == d["y"][idx]).mean()),
                            max_abs_logit_diff=maxdiff, device_infer_us_mean=float(np.mean(lat)))
    print(json.dumps(out["agreement"], indent=1))
    RESULTS.mkdir(exist_ok=True)
    f = RESULTS / f"b1_device_check_{time.strftime('%Y%m%d_%H%M%S')}.json"
    f.write_text(json.dumps(out, indent=2))
    print("saved", f)


def _host_int8_logits(L: b1sim.Learner, x) -> np.ndarray:
    out = np.zeros(L.n_out, np.float32)
    fn = L.lib.h_logits_int8
    fn.argtypes = [np.ctypeslib.ndpointer(np.int8, flags="C_CONTIGUOUS"), np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")]
    fn(np.ascontiguousarray(x, np.int8), out)
    return out


if __name__ == "__main__":
    main()
