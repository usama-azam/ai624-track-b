"""Week 3 host experiments for B1: intensity-normalised base model, pruning on top of it, final table.

Runs the 7-visitor protocol through the firmware learner (same C code as the board) at the fixed learning
budget and appends to results/b1_week3_runs.jsonl. The report is written by week3_report_b1.py.

    python week3_b1.py                 # all groups (about 6 min on a laptop)
    python week3_b1.py --only final    # one group: final | splits | recipe | pruned | seeds
    python week3_b1.py --train-models  # first (re)train wide_norm_qat, pruned67_norm and the 10 seed-study models
                                       # (about 4 min; pre-training is not bit-reproducible, so numbers move slightly)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import b1sim
import protocol as P

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "b1_week3_runs.jsonl"
BUDGET = 175104
BASE = dict(policy=2, evict=1, steps=60, lr=0.0003, b_new=4, b_rep=12, aug=1, imprint=1, seed=1234)
SPLITS = [(0, 8), (0, 4), (1, 4), (2, 4), (3, 8), (3, 4), (3, 2), (4, 4), (5, 8)]


def plan():
    rows = []
    for m in ("wide_qat", "wide_norm_qat"):                      # before / after, deployed configuration
        rows.append(("final", m, dict(split=3, bits=4)))
        rows.append(("final", m, dict(split=3, bits=4, imprint_margin=0.25)))
    for m in ("wide_qat", "wide_norm_qat"):
        for s, b in SPLITS:
            rows.append(("splits", m, dict(split=s, bits=b)))
    for kw in (dict(steps=30), dict(steps=120), dict(steps=120, imprint_margin=0.25), dict(lr=0.001), dict(lr=0.0001),
               dict(b_new=8, b_rep=8), dict(aug=0), dict(policy=1), dict(evict=0)):
        rows.append(("recipe", "wide_norm_qat", dict(split=3, bits=4) | kw))
    for m in ("pruned67", "pruned67_norm"):                      # further compression, old and new preprocessing
        for s, b in ((0, 8), (0, 4), (3, 8), (3, 4), (5, 8)):
            rows.append(("pruned", m, dict(split=s, bits=b)))
    for k in ("plain", "norm"):                                  # base-model seed study (if those models exist)
        for s in range(5):
            if (HERE.parent / "models" / f"_s_{k}_{s}" / "model_blob.bin").exists():
                rows.append(("seeds", f"_s_{k}_{s}", dict(split=3, bits=4)))
    return rows


def train_models():
    import subprocess
    import sys
    import torch
    from models import GestureCNN
    from prune_b1 import MODELS, prune
    run = lambda *args: subprocess.run([sys.executable, str(HERE / "train_base_robust.py"), *args], check=True)
    run("--name", "wide_norm_qat", "--p-amp", "0", "--amp-norm", "--seed", "0")
    sd = torch.load(MODELS / "wide_norm_qat" / "model.pt", weights_only=False)
    m = GestureCNN(**sd["arch"]); m.fold_bn(); m.load_state_dict(sd["state_dict"])
    small = prune(m, 0.67)
    init = MODELS / "_pruned67_norm_init"; init.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=small.state_dict(), arch=small.config()), init / "init.pt")
    run("--name", "pruned67_norm", "--widths", ",".join(str(c.out_channels) for c in small.convs), "--init-from", str(init / "init.pt"),
        "--qat-epochs", "40", "--p-amp", "0", "--amp-norm")
    for s in range(5):
        run("--name", f"_s_plain_{s}", "--p-amp", "0", "--seed", str(s))
        run("--name", f"_s_norm_{s}", "--p-amp", "0", "--amp-norm", "--seed", str(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--train-models", action="store_true")
    a = ap.parse_args()
    if a.train_models:
        train_models()
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r["tag"], r["model"], json.dumps(r["over"], sort_keys=True)))
    for tag, model, over in plan():
        if a.only and tag != a.only:
            continue
        key = (tag, model, json.dumps(over, sort_keys=True))
        if key in done:
            continue
        cfg = b1sim.Learner.default_cfg(**(BASE | over))
        r = P.run_protocol(model, cfg, BUDGET, verbose=False)
        r["tag"], r["over"] = tag, over
        with open(OUT, "a") as f:
            f.write(json.dumps(r) + "\n")
        if r["fits"]:
            s = r["summary"]
            print(f"[{tag}] {model} {over}: balanced {s['balanced_acc']['mean']:.3f}±{s['balanced_acc']['std']:.3f} "
                  f"old {s['old_acc']['mean']:.3f} taught {s['taught_acc']['mean']:.3f} "
                  f"mirror {s['twist_mirror_confusion']['mean']:.3f} cap {r['mem']['capacity']}", flush=True)
        else:
            print(f"[{tag}] {model} {over}: does not fit", flush=True)


if __name__ == "__main__":
    main()
