"""B1 Week 2 reporting (milestone 4): accuracy after every taught gesture, per-visitor results and spread,
and twist mirror confusion for every replay configuration. Reads results/b1_runs.jsonl (host runs of the
firmware learner, 175,104 B budget); writes results/b1_week2_curves.md and two figures.
    python week2_report_b1.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
FIGS = RES / "figs"
SPLIT = {0: "raw", 1: "conv1", 2: "conv2", 3: "conv3", 4: "conv4", 5: "gap"}
TAUGHT = ["circle_hor_cw", "circle_hor_ccw", "circle_ver_cw", "circle_ver_ccw", "twist_cw", "twist_ccw"]
VIS = ["C1", "J1", "J5", "M3", "S2", "U1", "Y3"]

runs = [json.loads(l) for l in open(RES / "b1_runs.jsonl")]
runs = [r for r in runs if "summary" in r]


BUDGET = 175104


def sel(tag, model=None, **kw):
    m = [r for r in runs if r["tag"] == tag and (model is None or r["model"] == model)
         and (r["budget"] == BUDGET or tag == "t2_noreplay")
         and all(r["cfg"].get(k) == v for k, v in kw.items())]
    return m[-1] if m else None


# (label, run) for the configurations people ask about
MAIN = [
    ("No replay, train everything", sel("t2_noreplay", split=0)),
    ("No replay, head only", sel("t2_noreplay", split=5)),
    ("Raw replay, float32", sel("t3_f32", split=0)),
    ("Raw replay, int8", sel("t3_raw_int8", split=0)),
    ("Latent conv3, float32", sel("t3_f32", split=3)),
    ("Latent conv3, 8-bit", sel("t4a_bits", split=3, bits=8)),
    ("Latent conv3, 4-bit", sel("t4a_bits", split=3, bits=4)),
    ("Latent gap, 8-bit", sel("t4a_bits", split=5, bits=8)),
    ("Deployed: wide_qat, conv3, 4-bit", sel("t4b_wide_qat", "wide_qat", split=3, bits=4)),
]
MAIN = [(a, r) for a, r in MAIN if r]


def ms(r, k):
    s = r["summary"][k]
    return f"{s['mean']:.3f} ± {s['std']:.3f}"


def twist_acc(r):
    v = [r["per_visitor"][u]["per_class"] for u in r["per_visitor"]]
    return [np.mean([p[t] for p in v]) for t in ("twist_cw", "twist_ccw")]


L = ["# B1 Week 2: accuracy after every taught gesture, per visitor, and twist confusion", "",
     "Host runs of the firmware learner (bit-identical to the board), learning budget 175,104 B, 7 visitors "
     "(C1 J1 J5 M3 S2 U1 Y3), 5 examples per taught gesture, taught in the fixed order below. "
     "Accuracy is on every remaining recording of each visitor over all gestures known so far. "
     "Balanced = mean of old-gesture and taught-gesture accuracy. All rows use the float `wide` model "
     "except the deployed row (`wide_qat`, the quantisation-aware version flashed on the board); the no-replay rows "
     "have no buffer. Source: `results/b1_runs.jsonl`; "
     "built by `python/week2_report_b1.py`.", ""]

# 1. curves
L += ["## 1. Balanced accuracy after each taught gesture (mean of 7 visitors)", "",
      "| configuration | capacity | " + " | ".join(f"after {t}" for t in TAUGHT) + " |",
      "|---|---|" + "---|" * 6]
for a, r in MAIN:
    cap = r["mem"].get("capacity", 0)
    L.append(f"| {a} | {cap} | " + " | ".join(f"{c['balanced_acc']:.3f}" for c in r["curve"]) + " |")
L += ["", "### Old vs taught accuracy after each gesture", "",
      "| configuration | " + " | ".join(TAUGHT) + " |", "|---|" + "---|" * 6]
for a, r in MAIN:
    L.append(f"| {a} | " + " | ".join(f"{c['old_acc']:.2f} / {c['taught_acc']:.2f}" for c in r["curve"]) + " |")
L.append("\nEach cell is old / taught accuracy after that gesture was added.")

# 2. per visitor
L += ["", "## 2. Final results per visitor (after all six gestures)", "",
      "| configuration | " + " | ".join(VIS) + " | mean ± std | old | taught |", "|---|" + "---|" * 10]
for a, r in MAIN:
    pv = r["per_visitor"]
    L.append(f"| {a} | " + " | ".join(f"{pv[u]['balanced_acc']:.3f}" if u in pv else "-" for u in VIS)
             + f" | **{ms(r, 'balanced_acc')}** | {ms(r, 'old_acc')} | {ms(r, 'taught_acc')} |")

# 3. twist mirror confusion, all replay configs
L += ["", "## 3. Twist mirror confusion (share of twist recordings labelled as the other twist)", "",
      "| configuration | mirror confusion | twist_cw acc | twist_ccw acc |", "|---|---|---|---|"]
rows = list(MAIN)
for s in (3, 4, 5):
    for pol in (1, 2):
        for ev in (0, 1):
            r = sel("t3_policy", split=s, policy=pol, evict=ev)
            if r:
                rows.append((f"Policy: {SPLIT[s]}, {'uniform' if pol == 1 else 'class-balanced'} draw, "
                             f"{'random' if ev == 0 else 'herding'} buffer", r))
for s in range(6):
    for b in (8, 4, 2):
        r = sel("t4a_bits", split=s, bits=b)
        if r:
            rows.append((f"Bits: {SPLIT[s]}, {b}-bit", r))
for a, r in rows:
    tc, tcc = twist_acc(r)
    L.append(f"| {a} | {ms(r, 'twist_mirror_confusion')} | {tc:.2f} | {tcc:.2f} |")

# 4. choice
dep = sel("t4b_wide_qat", "wide_qat", split=3, bits=4)
raw = sel("t4b_wide_qat", "wide_qat", split=0, bits=8)
L += ["", "## 4. Why conv3, 4-bit, class-balanced draw", "",
      f"- **Split:** with the deployed `wide_qat` model, conv3 at 4 bits ({ms(dep, 'balanced_acc')}) ties raw replay "
      f"at 8 bits ({ms(raw, 'balanced_acc')}): the gap is far inside the visitor spread. conv3 stores "
      f"{dep['mem']['capacity']} samples instead of {raw['mem']['capacity']}, and only the layers after conv3 "
      f"({dep['mem']['n_trainable']} of 10,412 parameters) are trained, so training memory and time on the board are smaller.",
      "- **Policy:** with the conv3/conv4/gap buffers, drawing replay samples class-balanced beats uniform drawing by "
      "about 3 balanced-accuracy points (conv3 8-bit: 0.685 vs 0.652; gap: 0.636 vs 0.603) and lifts twist_cw from 0.50 "
      "to 0.56 at conv3. Herding and random buffer selection tie (within 0.004), so herding is kept because it is deterministic.",
      "- **Bits:** 4-bit latents double the buffer against 8 bits at no measurable cost (conv3: 0.681 vs 0.684); "
      "2 bits loses 3 points at conv3 (0.650) because the taught gestures drop from 0.52 to 0.43.",
      "- **Twists:** the twist pair is the weak spot of every replay configuration. With the deployed model twist_ccw is "
      "recognised 91 % of the time but twist_cw only 58 %, and 16 % of twist recordings are given the other twist's "
      "label. Latent splits (conv3 and later) have less mirror confusion but also lower twist accuracy overall: their "
      "frozen early layers do not separate the two roll directions, so errors spread to other gestures instead.", ""]
(RES / "b1_week2_curves.md").write_text("\n".join(L), encoding="utf-8")

# figure 1: curves
FIGS.mkdir(exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647"]
show = [m for m in MAIN if m[0] in ("No replay, head only", "Raw replay, int8", "Latent conv3, 4-bit",
                                     "Latent gap, 8-bit", "Deployed: wide_qat, conv3, 4-bit", "No replay, train everything")]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
for i, (a, r) in enumerate(show):
    for ax, k in zip(axs, ("balanced_acc", "old_acc", "taught_acc")):
        ax.plot(range(1, 7), [c[k] for c in r["curve"]], "-o", color=C[i], lw=2, ms=5, label=a)
for ax, t in zip(axs, ("Balanced accuracy", "Old (base) gestures", "Taught gestures")):
    ax.set_title(t, loc="left", fontweight="bold"); ax.set_xticks(range(1, 7), [t.replace("circle_", "c_") for t in TAUGHT], rotation=30)
    ax.grid(alpha=.3); ax.set_ylim(0, 1)
axs[0].set_ylabel("accuracy (mean of 7 visitors)"); axs[1].set_xlabel("after teaching this gesture")
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=6, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(FIGS / "b1_w2_curves.png", dpi=150); plt.close(fig)

# figure 2: per visitor spread
fig, ax = plt.subplots(figsize=(10, 4.2))
for i, (a, r) in enumerate(MAIN):
    v = [r["per_visitor"][u]["balanced_acc"] for u in VIS if u in r["per_visitor"]]
    ax.scatter([i] * len(v), v, color="#257de0", alpha=.6, s=30)
    ax.errorbar(i, np.mean(v), yerr=np.std(v), fmt="s", color="#191919", capsize=5)
ax.set_xticks(range(len(MAIN)), [a.replace(", ", "\n", 1) for a, _ in MAIN], fontsize=8.5)
ax.set_ylabel("final balanced accuracy"); ax.set_title("Per-visitor final balanced accuracy (dots) and mean ± std", loc="left", fontweight="bold")
ax.grid(axis="y", alpha=.3); ax.set_ylim(0, 1)
fig.tight_layout(); fig.savefig(FIGS / "b1_w2_visitors.png", dpi=150); plt.close(fig)
print("wrote", RES / "b1_week2_curves.md")
