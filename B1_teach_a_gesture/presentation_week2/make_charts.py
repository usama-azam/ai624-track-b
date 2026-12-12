"""Charts for the B1 Week 2 slides and report. Reads the measured result files; writes SVGs next to this script.

    python make_charts.py
Sources: results/b1_runs.jsonl (host runs of the firmware learner, 175,104 B budget), results/b1_device_protocol_*.json
(board runs), results/b1_live_demo_*.json (live runs), results/b1_margin_sweep.json.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")

S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "svg.fonttype": "none", "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 10,
})

BUDGET = 175104
SPLITS = ["raw", "conv1", "conv2", "conv3", "conv4", "gap"]
TAUGHT = ["circle\nhor cw", "circle\nhor ccw", "circle\nver cw", "circle\nver ccw", "twist\ncw", "twist\nccw"]
VIS = ["C1", "J1", "J5", "M3", "S2", "U1", "Y3"]
runs = [json.loads(l) for l in open(os.path.join(RES, "b1_runs.jsonl"))]
runs = [r for r in runs if "summary" in r]


def sel(tag, model=None, **kw):
    m = [r for r in runs if r["tag"] == tag and (model is None or r["model"] == model)
         and (r["budget"] == BUDGET or tag == "t2_noreplay")
         and all(r["cfg"].get(k) == v for k, v in kw.items())]
    return m[-1] if m else None


def bal(r):
    return r["summary"]["balanced_acc"]["mean"]


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), bbox_inches="tight", transparent=True)
    plt.close(fig)


def line(ax, xs, ys, c, label, ls="-", lw=2.2, ms=7):
    ax.plot(xs, ys, ls, color=c, lw=lw, marker="o", ms=ms, mec="white", mew=1.5, label=label)


# ---- forgetting vs replay: balanced accuracy after each taught gesture -------------------------------
cfgs = [("No replay, train all layers", sel("t2_noreplay", split=0), S[7], "--"),
        ("No replay, head only", sel("t2_noreplay", split=5), S[3], "--"),
        ("Raw replay, int8 (90 slots)", sel("t3_raw_int8", split=0), S[2], "-"),
        ("Latent conv3, 4-bit (749 slots)", sel("t4a_bits", split=3, bits=4), S[1], "-"),
        ("Deployed: QAT model, conv3, 4-bit", sel("t4b_wide_qat", "wide_qat", split=3, bits=4), S[0], "-")]
fig, ax = plt.subplots(figsize=(7.6, 4.3))
for lab, r, c, ls in cfgs:
    ys = [p["balanced_acc"] for p in r["curve"]]
    line(ax, range(6), ys, c, lab, ls)
    if "Raw replay" in lab:
        continue   # ends at the same 0.77 as the deployed line
    ax.annotate(f"{ys[-1]:.2f}" + ("  (raw int8 too)" if "Deployed" in lab else ""), (5, ys[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=12, color=INK)
ax.set_xticks(range(6)); ax.set_xticklabels(TAUGHT, fontsize=11)
ax.set_ylim(0, 1); ax.set_ylabel("balanced accuracy")
ax.set_title("Accuracy after each gesture taught (mean of 7 visitors)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=11)
save(fig, "c_forget.svg")

# ---- split x bits: balanced accuracy and replay capacity -----------------------------------------------
bits = [(32, "float32", S[4]), (8, "8-bit", S[2]), (4, "4-bit", S[1]), (2, "2-bit", S[6])]
fig, axs = plt.subplots(1, 2, figsize=(13.0, 3.6), gridspec_kw={"wspace": 0.22})
for b, lab, c in bits:
    rr = [sel("t3_f32", split=i) if b == 32 else sel("t4a_bits", split=i, bits=b) for i in range(6)]
    line(axs[0], range(6), [bal(r) for r in rr], c, lab)
    line(axs[1], range(6), [r["mem"]["capacity"] for r in rr], c, lab)
qat = sel("t4b_wide_qat", "wide_qat", split=3, bits=4)
axs[0].plot([3], [bal(qat)], "*", color=S[0], ms=17, mec="white", mew=1.2, label="QAT model, 4-bit")
axs[0].annotate("deployed", (3, bal(qat)), xytext=(10, 6), textcoords="offset points", fontsize=12, color=INK)
axs[0].set_ylim(0.55, 0.85); axs[0].set_ylabel("balanced accuracy")
axs[0].set_title("Accuracy by split point and storage")
axs[1].set_yscale("log"); axs[1].set_ylabel("replay slots in 175 KB")
axs[1].set_title("Replay capacity by split point and storage")
for a in axs:
    a.set_xticks(range(6)); a.set_xticklabels(SPLITS)
axs[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.13), ncol=5, fontsize=11)
save(fig, "c_splits.svg")

# ---- replay sampling policies (herding buffer) ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.6, 4.0))
x = np.arange(3); w = 0.36
for j, (pol, lab, c) in enumerate([(1, "uniform draw", S[3]), (2, "class-balanced draw", S[0])]):
    v = [bal(sel("t3_policy", split=s, policy=pol, evict=1)) for s in (3, 4, 5)]
    bars = ax.bar(x + (j - 0.5) * w, v, w * 0.92, color=c, label=lab)
    for bx, by in zip(x + (j - 0.5) * w, v):
        ax.text(bx, by + 0.006, f"{by:.3f}", ha="center", fontsize=11, color=INK)
ax.set_xticks(x); ax.set_xticklabels(["conv3", "conv4", "gap"])
ax.set_ylim(0.5, 0.72); ax.set_ylabel("balanced accuracy")
ax.set_title("Replay draw policy (8-bit latents)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=11)
save(fig, "c_policy.svg")

# ---- per-visitor spread ---------------------------------------------------------------------------------
pv = [("Deployed: QAT, conv3 4-bit", qat, S[0]),
      ("Raw replay, int8", sel("t3_raw_int8", split=0), S[2]),
      ("Latent conv3, 4-bit", sel("t4a_bits", split=3, bits=4), S[1]),
      ("No replay, head only", sel("t2_noreplay", split=5), S[3])]
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for i, (lab, r, c) in enumerate(pv):
    ys = [r["per_visitor"][v]["balanced_acc"] for v in VIS]
    ax.scatter([i] * 7, ys, s=60, color=c, edgecolor="white", linewidth=1.2, zorder=3)
    m = np.mean(ys)
    ax.plot([i - 0.25, i + 0.25], [m, m], color=INK, lw=2, zorder=4)
    ax.text(i + 0.3, m, f"{m:.3f}\n± {np.std(ys):.3f}", va="center", fontsize=11, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels([p[0].replace(", ", ",\n").replace(": ", ":\n") for p in pv], fontsize=10.5)
ax.set_xlim(-0.5, 3.9); ax.set_ylim(0.3, 0.95); ax.set_ylabel("balanced accuracy, one dot per visitor")
ax.set_title("Spread across the 7 visitors")
save(fig, "c_visitors.svg")

# ---- on the board: training time per gesture -------------------------------------------------------------
dev = [("raw 8-bit", "b1_device_protocol_C1_s0_b8_20261205_190258.json"),
       ("conv3 8-bit", "b1_device_protocol_C1_s3_b8_20261205_185024.json"),
       ("conv3 4-bit", "b1_device_protocol_C1_s3_b4_20261205_184602.json"),
       ("conv3 2-bit", "b1_device_protocol_C1_s3_b2_20261205_185456.json"),
       ("gap 8-bit", "b1_device_protocol_C1_s5_b8_20261205_190535.json")]
pre, fb, rest, acc = [], [], [], []
for _, f in dev:
    d = json.load(open(os.path.join(RES, f)))
    t = d["device_train"]
    p = np.mean([float(s["prefix_ms"]) for s in t]) / 1000
    q = np.mean([float(s["fwd_bwd_ms"]) for s in t]) / 1000
    tot = np.mean([float(s["total_ms"]) for s in t]) / 1000
    pre.append(p); fb.append(q); rest.append(tot - p - q); acc.append(d["device_metrics"]["balanced_acc"])
fig, ax = plt.subplots(figsize=(6.6, 3.9))
y = np.arange(len(dev))[::-1]
ax.barh(y, pre, 0.62, color=S[3], label="frozen int8 part (prefix)")
ax.barh(y, fb, 0.62, left=pre, color=S[0], label="float training (forward + backward)")
ax.barh(y, rest, 0.62, left=np.add(pre, fb), color=MUTED, label="update + buffer insert")
for yi, a, b, c, ac in zip(y, pre, fb, rest, acc):
    ax.text(a + b + c + 1, yi, f"{a + b + c:.1f} s", va="center", fontsize=12, color=INK)
ax.set_yticks(y); ax.set_yticklabels([n for n, _ in dev]); ax.grid(axis="y", visible=False)
ax.set_xlim(0, 90); ax.set_xlabel("seconds per taught gesture (board timer)")
ax.set_title("Training time on the Nano, per gesture")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=10.5)
save(fig, "c_device.svg")

# ---- SRAM: where the 256 KB go -------------------------------------------------------------------------
parts = [("core, drivers,\ninference", 65416, "#9aa5b4"), ("weights", 22544, S[0]), ("gradients", 22544, "#5d9ee9"),
         ("momentum", 22544, "#94c0f2"), ("activations +\nnew examples", 6176 + 3072 + 102, S[3]),
         ("replay buffer\n749 × 131 B", 98122, S[1]), ("stack, heap,\nstate", 262144 - 65416 - 175104 - 15360, "#d6dbe3"),
         ("free", 15360, "#ffffff")]
fig, ax = plt.subplots(figsize=(11.5, 2.3))
left = 0
for i, (lab, v, c) in enumerate(parts):
    ax.barh(0, v / 1024, left=left / 1024, color=c, edgecolor="white" if c != "#ffffff" else MUTED, lw=1.5, height=0.6)
    cx = (left + v / 2) / 1024
    ax.text(cx, 0.48 if i % 2 == 0 else -0.48, f"{lab.split(chr(10))[0]}\n{v / 1024:.1f} KB" if v > 9000 else f"{v / 1024:.1f} KB",
            ha="center", va="bottom" if i % 2 == 0 else "top", fontsize=10.5, color=INK)
    left += v
ax.axvline(65416 / 1024, color=INK2, lw=1, ls=":")
ax.axvline((65416 + 175104) / 1024, color=INK2, lw=1, ls=":")
ax.plot([65416 / 1024, (65416 + 175104) / 1024], [-1.25, -1.25], color=S[0], lw=2)
ax.text((65416 + 175104 / 2) / 1024, -1.35, "learning budget 175,104 B (fixed)", ha="center", va="top", fontsize=11.5, color=S[0],
        fontweight="bold")
ax.set_xlim(0, 256); ax.set_ylim(-1.75, 1.1); ax.set_yticks([]); ax.grid(False)
ax.spines["left"].set_visible(False); ax.set_xlabel("KB of the Nano's 256 KB SRAM (measured)")
save(fig, "c_sram.svg")

# ---- live runs -----------------------------------------------------------------------------------------
live = [("Run 1\nno re-teach", 14 / 18, 1 / 6, 0 / 10),
        ("Run 2\n10 re-taught", 15 / 18, 4 / 6, 3 / 10),
        ("Run 3\n14 re-taught + pause", 16 / 18, 6 / 6, 4 / 14)]
fig, ax = plt.subplots(figsize=(6.8, 3.9))
x = np.arange(3); w = 0.26
labs = [("new gestures, right after teaching", S[0]), ("twists at the end", S[2]), ("original gestures at the end", S[1])]
for j, (lab, c) in enumerate(labs):
    v = [r[1 + j] for r in live]
    ax.bar(x + (j - 1) * w, v, w * 0.92, color=c, label=lab)
    for bx, by in zip(x + (j - 1) * w, v):
        ax.text(bx, by + 0.02, f"{by:.0%}", ha="center", fontsize=10.5, color=INK)
ax.set_xticks(x); ax.set_xticklabels([r[0] for r in live], fontsize=11)
ax.set_ylim(0, 1.12); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_yticklabels(["0", "25 %", "50 %", "75 %", "100 %"])
ax.set_title("Live on the Nano, one person, 2026-12-05")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=10.5)
save(fig, "c_live.svg")
print("charts written to", HERE)
