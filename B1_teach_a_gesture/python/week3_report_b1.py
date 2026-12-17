"""Builds results/b1_week3_report.md from results/b1_week3_runs.jsonl (python week3_b1.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
V = ["C1", "J1", "J5", "M3", "S2", "U1", "Y3"]
SPLIT = {0: "raw", 1: "conv1", 2: "conv2", 3: "conv3", 4: "conv4", 5: "gap"}


def main():
    R = [json.loads(l) for l in (RES / "b1_week3_runs.jsonl").read_text().splitlines()]

    def get(tag, model, **kw):
        return next((r for r in R if r["tag"] == tag and r["model"] == model and r["over"] == kw), None)

    def ms(r, k):
        return "%.3f ± %.3f" % (r["summary"][k]["mean"], r["summary"][k]["std"])

    def row(label, r):
        return f"| {label} | {r['mem']['capacity']} | {r['mem']['n_trainable']} | {ms(r, 'balanced_acc')} | {ms(r, 'old_acc')} | {ms(r, 'taught_acc')} | {ms(r, 'twist_mirror_confusion')} |"

    def base(m):
        return json.loads((HERE.parent / "models" / m / "base_results.json").read_text())
    H = "| configuration | replay slots | trained params | balanced | old | taught | twist mirror |\n|---|---|---|---|---|---|---|"
    o = ["# B1 Week 3: host results (learning budget 175,104 B, 7 visitors, mean ± std across visitors)", "",
         "Firmware learner compiled for the host (same C sources as the board). Built by `python/week3_report_b1.py` from "
         "`results/b1_week3_runs.jsonl` (`python week3_b1.py`). Learner recipe unless stated: 60 SGD steps, lr 0.0003, 4 new + 12 replayed "
         "samples per step, class-balanced draw, herding, imprint. Board measurements for these models are still to be taken (last section).", ""]
    a, b = get("final", "wide_qat", split=3, bits=4), get("final", "wide_norm_qat", split=3, bits=4)
    o += ["## 1. Intensity normalisation in the preprocessing (new base model `wide_norm_qat`)", "",
          "Motivation: `results/b1_week3_gap.md`. Change: `b1_preprocess` scales the movement of each gesture to a fixed intensity "
          "(blob version 2, parameters in `models/wide_norm_qat/export.json`); the same plain CNN is trained on inputs normalised the same way "
          "(`train_base_robust.py --amp-norm --p-amp 0`). Parameters, MACs, flash blob and SRAM plan are unchanged.", "", H,
          row("before: `wide_qat`, latent conv3, 4-bit (firmware default)", a), row("after: `wide_norm_qat`, same learner configuration", b),
          row("after, raw replay, 4-bit", get("splits", "wide_norm_qat", split=0, bits=4)),
          row("after, conv3 4-bit, 120 steps", get("recipe", "wide_norm_qat", split=3, bits=4, steps=120)), "",
          "Base gestures, int8, visitors: %.3f -> %.3f." % (base("wide_qat")["int8_acc_visitors_base"], base("wide_norm_qat")["int8_acc_visitors_base"]), "",
          "Per visitor (balanced):", "", "| configuration | " + " | ".join(V) + " |", "|---|" + "---|" * len(V)]
    for lab, r in (("before, conv3 4-bit", a), ("after, conv3 4-bit", b), ("after, raw 4-bit", get("splits", "wide_norm_qat", split=0, bits=4)),
                   ("after, conv3 4-bit, 120 steps", get("recipe", "wide_norm_qat", split=3, bits=4, steps=120))):
        o.append(f"| {lab} | " + " | ".join("%.3f" % r["per_visitor"][v]["balanced_acc"] for v in V) + " |")
    seeds = {k: [r for r in R if r["tag"] == "seeds" and r["model"].startswith(f"_s_{k}_")] for k in ("plain", "norm")}
    if seeds["plain"] and seeds["norm"]:
        o += ["", "Base-model seed study (5 pre-training seeds each, conv3 4-bit, same learner; the models are not kept in the repo):", "",
              "| pre-training | balanced per seed | mean ± std over seeds | old | taught |", "|---|---|---|---|---|"]
        for k, lab in (("plain", "as before (no intensity normalisation)"), ("norm", "with intensity normalisation")):
            bal = [r["summary"]["balanced_acc"]["mean"] for r in seeds[k]]
            o.append(f"| {lab} | " + " ".join("%.3f" % x for x in bal) + " | %.3f ± %.3f | %.3f | %.3f |" % (
                np.mean(bal), np.std(bal), np.mean([r["summary"]["old_acc"]["mean"] for r in seeds[k]]), np.mean([r["summary"]["taught_acc"]["mean"] for r in seeds[k]])))
        o += ["", "The pre-training seed alone moves balanced accuracy by about ±0.03, so single-model differences below that are ties. "
              "Pre-training is not bit-reproducible between runs (multi-threaded float sums); `models/wide_norm_qat` is the seed-0 model that was evaluated here."]
    o += ["", "## 2. Split and replay bit-width, before and after", "",
          "| split, bits | slots | `wide_qat` balanced | old / taught | `wide_norm_qat` balanced | old / taught | twist mirror (new) |", "|---|---|---|---|---|---|---|"]
    for r2 in [r for r in R if r["tag"] == "splits" and r["model"] == "wide_norm_qat"]:
        r1 = get("splits", "wide_qat", **r2["over"])
        o.append(f"| {SPLIT[r2['over']['split']]}, {r2['over']['bits']}-bit | {r2['mem']['capacity']} | {ms(r1, 'balanced_acc')} | "
                 f"{r1['summary']['old_acc']['mean']:.2f} / {r1['summary']['taught_acc']['mean']:.2f} | {ms(r2, 'balanced_acc')} | "
                 f"{r2['summary']['old_acc']['mean']:.2f} / {r2['summary']['taught_acc']['mean']:.2f} | {r2['summary']['twist_mirror_confusion']['mean']:.3f} |")
    o += ["", "## 3. Recipe around the default (`wide_norm_qat`, conv3, 4-bit)", "", "| change | balanced | old | taught | twist mirror |", "|---|---|---|---|---|",
          f"| default | {ms(b, 'balanced_acc')} | {ms(b, 'old_acc')} | {ms(b, 'taught_acc')} | {ms(b, 'twist_mirror_confusion')} |"]
    m25 = get("final", "wide_norm_qat", split=3, bits=4, imprint_margin=0.25)
    o.append(f"| imprint_margin 0.25 | {ms(m25, 'balanced_acc')} | {ms(m25, 'old_acc')} | {ms(m25, 'taught_acc')} | {ms(m25, 'twist_mirror_confusion')} |")
    for r in [r for r in R if r["tag"] == "recipe"]:
        lab = ", ".join(f"{k} {v}" for k, v in r["over"].items() if k not in ("split", "bits"))
        o.append(f"| {lab} | {ms(r, 'balanced_acc')} | {ms(r, 'old_acc')} | {ms(r, 'taught_acc')} | {ms(r, 'twist_mirror_confusion')} |")
    o += ["", "policy 1 = uniform replay draw (default 2 = class-balanced); evict 0 = random buffer selection (default 1 = herding).", "",
          "## 4. Further compression: channel pruning + QAT, and narrow-in-full against wide-selective", "",
          "| model | params | MACs | base acc int8 (visitors) | split, bits | slots | trained params | balanced | old | taught |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m in ("wide_qat", "wide_norm_qat", "pruned67", "pruned67_norm"):
        bm = base(m)
        for s, bits in ((0, 8), (0, 4), (3, 8), (3, 4), (5, 8)):
            r = get("pruned", m, split=s, bits=bits) or get("splits", m, split=s, bits=bits)
            if r:
                o.append(f"| {m} | {bm['total_params']} | {bm['total_macs']} | {bm['int8_acc_visitors_base']:.3f} | {SPLIT[s]}, {bits}-bit | {r['mem']['capacity']} | "
                         f"{r['mem']['n_trainable']} | {ms(r, 'balanced_acc')} | {ms(r, 'old_acc')} | {ms(r, 'taught_acc')} |")
    o += ["", "`pruned67*`: L1 channel pruning of the wide model to widths 11-16-21-32, then 40 QAT epochs. `pruned67_norm` is pruned from `wide_norm_qat`.", "",
          "## 5. Still to be measured on the board", "",
          "Nothing in this file was run on the Nano. Needed for the final table, with the firmware rebuilt for each model (`python use_model.py <name>`, upload):",
          "- `python device_check.py --model <name>`: flash, SRAM, per-layer and preprocessing time, host/board agreement on 150 recordings;",
          "- `python device_protocol.py --model <name> --visitor C1 --split <s> --bits <b>`: training time per gesture, losses and predictions against the host;",
          "- `python nano_dataset.py record` + `eval`, then `python live_demo.py --teach all`: live accuracy with gestures done at dataset intensity.", ""]
    (RES / "b1_week3_report.md").write_text("\n".join(o))
    print("\n".join(o))


if __name__ == "__main__":
    main()
