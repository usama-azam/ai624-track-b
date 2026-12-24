"""All B1 host sweeps (Tasks 2-4) through the firmware learner, at a FIXED learning budget.

    python experiments.py                             # all groups at the default budget, 175,104 B
    python experiments.py --only t3 t4                # some groups (--budget N for another budget)
    python experiments.py --report                    # tables + plots from results/b1_runs.jsonl

Groups
  t2  forgetting without replay (head only -> deeper -> full), memory wall table
  t3  raw vs latent replay at every split with float32 storage, buffer sized to the budget;
      two drawing policies x two buffer-selection policies
  t4a replay quantisation 8/4/2 bit at every split (samples gained, accuracy, starved splits)
  t4b structured pruning + QAT: pruned net trained in full vs wide net trained selectively
  abl lineage ablations of the training recipe (lr, steps, augmentation, imprinting)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import b1sim
from protocol import RESULTS, run_protocol

HERE = Path(__file__).resolve().parent
RUNS = RESULTS / "b1_runs.jsonl"
BIG = 4 * 1024 * 1024
BASE = dict(steps=60, b_new=4, b_rep=12, aug=1, imprint=1, lr=3e-4, momentum=0.9, seed=1234,
            evict=1, policy=2, bits=8, cap_limit=0)
SPLITS = [0, 1, 2, 3, 4, 5]
SPLIT_NAME = {0: "raw", 1: "conv1", 2: "conv2", 3: "conv3", 4: "conv4", 5: "gap"}


def plan(budget):
    E = []
    for s in SPLITS:
        E.append(("t2_noreplay", "wide", dict(split=s, policy=0), BIG))
    for s in SPLITS:
        E.append(("t3_f32", "wide", dict(split=s, bits=32), budget))
    E.append(("t3_raw_int8", "wide", dict(split=0, bits=8), budget))
    for s in (3, 4, 5):
        for pol in (1, 2):
            for ev in (0, 1):
                E.append(("t3_policy", "wide", dict(split=s, bits=8, policy=pol, evict=ev), budget))
    for s in SPLITS:
        for bits in (8, 4, 2):
            E.append(("t4a_bits", "wide", dict(split=s, bits=bits), budget))
    for model in ("pruned67", "wide_qat"):  # wide_qat is the deployed model
        for s in (0, 3, 5):
            for bits in (8, 4):
                E.append(("t4b_" + model, model, dict(split=s, bits=bits), budget))
    for k, vals in dict(lr=[1e-3, 3e-4, 1e-4], steps=[30, 60, 120], aug=[0, 1], imprint=[0, 1], b_rep=[4, 12, 24]).items():
        for v in vals:
            E.append(("abl_" + k, "wide", {"split": 3, "bits": 4, k: v}, budget))
    return E


def memory_wall(budget: int, model="wide") -> list[dict]:
    """Learning memory per split with zero replay entries, vs the budget."""
    L = b1sim.Learner((HERE.parent / "models" / model / "model_blob.bin").read_bytes())
    rows = []
    for s in SPLITS:
        cfg = b1sim.Learner.default_cfg(**{**BASE, "split": s, "bits": 32})
        rc, m = L.configure(cfg, BIG)
        rows.append(dict(split=s, name=SPLIT_NAME[s], n_trainable=m["n_trainable"],
                         params_w=m["params_w"], params_g=m["params_g"], params_v=m["params_v"],
                         acts=m["acts"], new_raw=m["new_raw"], required_min=m["required_min"],
                         fits=m["required_min"] <= budget, budget=budget,
                         latent_n=m["latent_n"]))
    return rows


def run(groups, budget):
    RESULTS.mkdir(exist_ok=True)
    done = set()
    if RUNS.exists():
        for line in RUNS.read_text().splitlines():
            r = json.loads(line)
            done.add((r.get("tag"), r["model"], json.dumps(r["cfg"], sort_keys=True), r["budget"]))
    for tag, model, over, b in plan(budget):
        if groups and not any(tag.startswith(g) for g in groups):
            continue
        cfg = b1sim.Learner.default_cfg(**{**BASE, **over})
        key = (tag, model, json.dumps(cfg.as_dict(), sort_keys=True), b)
        if key in done:
            continue
        print(f"[{tag}] {model} {over} budget={b}")
        r = run_protocol(model, cfg, b, verbose=False)
        r["tag"] = tag
        with open(RUNS, "a") as f:
            f.write(json.dumps(r) + "\n")
        if r["fits"]:
            s = r["summary"]
            print(f"    balanced {s['balanced_acc']['mean']:.3f}±{s['balanced_acc']['std']:.3f} old {s['old_acc']['mean']:.3f}"
                  f" taught {s['taught_acc']['mean']:.3f} cap {r['mem']['capacity']} filled {r['mem']['filled']}")
        else:
            print(f"    DOES NOT FIT: needs {r['mem']['required_min']} B")
    mw = memory_wall(budget)
    (RESULTS / "b1_memory_wall.json").write_text(json.dumps(mw, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ report
def load_runs(budget):
    rs = [json.loads(l) for l in RUNS.read_text().splitlines()]
    return [r for r in rs if r["budget"] in (budget, BIG)]


def fmt(r, k="balanced_acc"):
    if not r["fits"]:
        return "does not fit"
    s = r["summary"][k]
    return f"{s['mean']:.3f} ± {s['std']:.3f}"


def report(budget):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rs = load_runs(budget)
    out = RESULTS / "b1_report.md"
    figs = RESULTS / "figs"; figs.mkdir(exist_ok=True)
    L = [f"# B1 host results (learning budget {budget} B)\n",
         "All numbers: firmware learner compiled for the host, 7 visitors, mean ± std across visitors.\n"]

    def sel(tag, model="wide", **kw):
        return [r for r in rs if r.get("tag") == tag and r["model"] == model and all(r["cfg"][k] == v for k, v in kw.items())]

    # memory wall
    mw = json.loads((RESULTS / "b1_memory_wall.json").read_text())
    L.append("## Memory wall (learning memory with an empty replay buffer, float32 SGD+momentum)\n")
    L.append("| split | trainable params | weights | grads | momentum | activations | new raw | total | fits |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for m in mw:
        L.append(f"| {m['name']} | {m['n_trainable']} | {m['params_w']} | {m['params_g']} | {m['params_v']} | {m['acts']} | "
                 f"{m['new_raw']} | {m['required_min']} | {'yes' if m['fits'] else '**no**'} |")

    L.append("\n## Task 2 — forgetting without replay (unbounded budget, host only)\n")
    L.append("| trainable from | balanced | old | taught | mirror conf. |")
    L.append("|---|---|---|---|---|")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for s in SPLITS:
        r = sel("t2_noreplay", split=s)
        if not r:
            continue
        r = r[-1]
        L.append(f"| {SPLIT_NAME[s]} | {fmt(r)} | {fmt(r, 'old_acc')} | {fmt(r, 'taught_acc')} | {fmt(r, 'twist_mirror_confusion')} |")
        ax[0].plot(range(1, 7), [c["old_acc"] for c in r["curve"]], marker="o", label=f"after {SPLIT_NAME[s]}")
        ax[1].plot(range(1, 7), [c["taught_acc"] for c in r["curve"]], marker="o", label=f"after {SPLIT_NAME[s]}")
    for a_, t in zip(ax, ["old-gesture accuracy", "taught-gesture accuracy"]):
        a_.set_xlabel("gestures taught"); a_.set_title(t); a_.set_ylim(0, 1); a_.grid(alpha=.3)
    ax[0].legend(fontsize=7, title="split (no replay)")
    fig.tight_layout(); fig.savefig(figs / "b1_t2_forgetting.png", dpi=150); plt.close(fig)

    L.append("\n## Task 3 — raw vs latent replay (float32 storage, class-balanced draw, herding)\n")
    L.append("| split | capacity | balanced | old | taught |")
    L.append("|---|---|---|---|---|")
    for s in SPLITS:
        r = sel("t3_f32", split=s)
        if r:
            r = r[-1]
            L.append(f"| {SPLIT_NAME[s]} | {r['mem']['capacity'] if r['fits'] else '-'} | {fmt(r)} | {fmt(r, 'old_acc')} | {fmt(r, 'taught_acc')} |")
    r = sel("t3_raw_int8", split=0)
    if r:
        r = r[-1]
        L.append(f"| raw (int8 input) | {r['mem']['capacity'] if r['fits'] else '-'} | {fmt(r)} | {fmt(r, 'old_acc')} | {fmt(r, 'taught_acc')} |")

    L.append("\n### Replay policies (int8 latents)\n")
    L.append("| split | draw | buffer selection | balanced | old | taught |")
    L.append("|---|---|---|---|---|---|")
    for s in (3, 4, 5):
        for pol in (1, 2):
            for ev in (0, 1):
                r = sel("t3_policy", split=s, policy=pol, evict=ev)
                if r:
                    r = r[-1]
                    L.append(f"| {SPLIT_NAME[s]} | {'uniform' if pol == 1 else 'class-balanced'} | "
                             f"{'random' if ev == 0 else 'herding'} | {fmt(r)} | {fmt(r, 'old_acc')} | {fmt(r, 'taught_acc')} |")

    L.append("\n## Task 4a — replay quantisation\n")
    L.append("| split | bits | entry bytes | capacity | balanced | old | taught |")
    L.append("|---|---|---|---|---|---|---|")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for bits, tag in ((32, "t3_f32"), (8, "t4a_bits"), (4, "t4a_bits"), (2, "t4a_bits")):
        xs, ys = [], []
        for s in SPLITS:
            r = sel(tag, split=s, bits=bits)
            if not r:
                continue
            r = r[-1]
            L.append(f"| {SPLIT_NAME[s]} | {bits} | {r['mem']['entry_bytes']} | {r['mem']['capacity'] if r['fits'] else '-'} | "
                     f"{fmt(r)} | {fmt(r, 'old_acc')} | {fmt(r, 'taught_acc')} |")
            if r["fits"]:
                xs.append(s); ys.append(r["summary"]["balanced_acc"]["mean"])
        ax.plot(xs, ys, marker="o", label=f"{bits}-bit")
    ax.set_xticks(SPLITS, [SPLIT_NAME[s] for s in SPLITS]); ax.set_xlabel("split (latent replay after ...)")
    ax.set_ylabel("balanced accuracy"); ax.set_title(f"Balanced accuracy at a fixed {budget // 1024} KB budget")
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(figs / "b1_t4a_split_bits.png", dpi=150); plt.close(fig)

    L.append("\n## Task 4b — pruning + QAT vs selective training of the wide net (same budget)\n")
    L.append("| model | split | bits | trainable params | capacity | balanced | old | taught |")
    L.append("|---|---|---|---|---|---|---|---|")
    for model, tag in (("wide", "t4a_bits"), ("pruned67", "t4b_pruned67"), ("wide_qat", "t4b_wide_qat")):
        for s in (0, 3, 5):
            for bits in (8, 4):
                r = sel(tag, model=model, split=s, bits=bits)
                if r:
                    r = r[-1]
                    L.append(f"| {model} | {SPLIT_NAME[s]} | {bits} | {r['mem'].get('n_trainable', '-')} | "
                             f"{r['mem']['capacity'] if r['fits'] else '-'} | {fmt(r)} | {fmt(r, 'old_acc')} | {fmt(r, 'taught_acc')} |")

    L.append("\n## Recipe ablations (split conv3, 4-bit)\n")
    L.append("| knob | value | balanced | old | taught |")
    L.append("|---|---|---|---|---|")
    for k in ("lr", "steps", "aug", "imprint", "b_rep"):
        for r in [r for r in rs if r.get("tag") == "abl_" + k]:
            L.append(f"| {k} | {r['cfg'][k]:g} | {fmt(r)} | {fmt(r, 'old_acc')} | {fmt(r, 'taught_acc')} |")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=175104)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        run(a.only, a.budget)
    report(a.budget)


if __name__ == "__main__":
    main()
