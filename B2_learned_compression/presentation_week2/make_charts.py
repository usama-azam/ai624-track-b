"""Charts for the B2 Week 2 slides. Reads the measured result files; writes SVGs next to this script."""
import csv, json, os, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
B2 = os.path.dirname(HERE)
RUNS = os.path.join(B2, "runs")
RES = os.path.join(B2, "results")

S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b5b5b5"

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "svg.fonttype": "none", "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 10,
})


def kodak(path):
    return json.load(open(os.path.join(RUNS, path, "metrics.json")))


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), bbox_inches="tight", transparent=True)
    plt.close(fig)


def line(ax, xs, ys, c, label, ls="-", lw=2.2, ms=7):
    ax.plot(xs, ys, ls, color=c, lw=lw, marker="o", ms=ms, mec="white", mew=1.5, label=label)


# ---- Slide 2: full evaluation of the Week 1 encoders + decoder capacity ------------------------
enc = [("explore_s222_D2", "s222 (chosen)", 248), ("explore_mcucoder_D2", "mcucoder (baseline)", 248),
       ("explore_s222_dw_D2", "s222_dw", 248), ("explore_mcu_gdn_D2", "mcu_gdn", 248),
       ("explore_mcu_n16_D2", "mcu_n16", 248), ("explore_mcu_s16_n48_D2", "mcu_s16_n48", 62)]
fig, axs = plt.subplots(1, 2, figsize=(13, 5.6))
for i, (tag, lab, cb) in enumerate(enc):
    rows = kodak(f"stage1/b2_out/{tag}")["kodak"]
    x = [r["k"] * cb / 1000 for r in rows]
    axs[0].plot(x, [r["psnr"] for r in rows], "-", color=S[i], lw=2.6 if i == 0 else 1.8,
                marker="o", ms=5, mec="white", mew=1, label=lab, zorder=5 - i * 0.1)
    axs[1].plot(x, [r["lpips"] for r in rows], "-", color=S[i], lw=2.6 if i == 0 else 1.8,
                marker="o", ms=5, mec="white", mew=1, label=lab, zorder=5 - i * 0.1)
axs[0].set_title("PSNR (dB, higher is better)")
axs[1].set_title("LPIPS (lower is better)")
for a in axs:
    a.set_xlabel("payload per camera frame (KB)")
    a.set_xlim(0, 4.1)
axs[0].legend(loc="lower right", fontsize=11.5)
fig.tight_layout(w_pad=3)
save(fig, "c_explore.svg")

fig, ax = plt.subplots(figsize=(6.4, 5.6))
for i, (d, p) in enumerate([("D1", "0.07 M"), ("D2", "0.31 M"), ("D3", "1.57 M"), ("D4", "4.41 M")]):
    rows = kodak(f"stage2/b2_out/decab_s222_{d}")["kodak"]
    line(ax, [r["k"] for r in rows], [r["psnr"] for r in rows], S[i], f"{d}  {p} params", lw=2, ms=5)
ax.set_title("Decoder capacity: PSNR (dB) vs channels sent")
ax.set_xlabel("channels sent  k")
ax.set_xticks([1, 3, 6, 9, 12, 16])
ax.legend(loc="lower right", fontsize=11.5)
save(fig, "c_decab.svg")

# ---- Slide 3: final model vs Swin, channel saturation, QAT -------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.8))
runs = [("stage2/b2_out/final_s222_D3", "Final s222 + D3 (CNN, 1.57 M, 60k)", S[0], "-"),
        ("stage2/b2_out/alt_s222_swin", "Alternative: Swin (4.21 M, same latent)", S[1], "-"),
        ("stage2/b2_out/decab_s222_D3", "Ablation s222 + D3 (20k steps)", MUTED, "--")]
for path, lab, c, ls in runs:
    rows = kodak(path)["kodak"]
    line(ax, [r["k"] for r in rows], [r["psnr"] for r in rows], c, lab, ls=ls, lw=2.2, ms=6)
ax.set_title("Final codec: PSNR (dB) vs channels sent")
ax.set_xlabel("channels sent  k   (248 B each)")
ax.set_xticks([1, 3, 6, 9, 12, 16])
ax.set_ylim(19, 29)
ax.legend(loc="lower right", fontsize=11)
save(fig, "c_final.svg")


def useful(path, thr=0.05):
    rows = kodak(path)["kodak"]
    last = 1
    for a, b in zip(rows, rows[1:]):
        if b["psnr"] - a["psnr"] > thr:
            last = b["k"]
    return last


print("useful channels (gain > 0.05 dB):",
      {p: useful(p) for p in ["stage1/b2_out/explore_s222_D2", "stage2/b2_out/decab_s222_D3",
                              "stage2/b2_out/final_s222_D3"]})

fig, ax = plt.subplots(figsize=(5.6, 4.8))
bits = [4, 5, 6]
ptq, qat = [], []
for b in bits:
    m = kodak(f"stage2/b2_out/qat_s222_D3_b{b}")
    ptq.append(m["before_ptq"][-1]["psnr"]); qat.append(m["after_qat"][-1]["psnr"])
xs = range(len(bits))
w = 0.36
b1 = ax.bar([x - w / 2 - 0.01 for x in xs], ptq, w, color=MUTED, label="int8 PTQ (before)")
b2 = ax.bar([x + w / 2 + 0.01 for x in xs], qat, w, color=S[0], label="QAT (after)")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.05, f"{r.get_height():.2f}",
                ha="center", va="bottom", fontsize=11, color=INK)
fl = kodak("stage2/b2_out/final_s222_D3")["kodak"][-1]["psnr"]
ax.axhline(fl, color=INK2, lw=1.2, ls=":")
ax.text(-0.42, fl + 0.04, f"float model {fl:.2f}", ha="left", va="bottom", fontsize=11, color=INK2)
ax.set_xticks(list(xs), [f"{b}-bit latent" + ("\n(deployed)" if b == 5 else "") for b in bits])
ax.set_ylim(26, 28.6)
ax.set_title("int8 quantisation: PSNR (dB) at k = 16")
ax.legend(loc="upper left", fontsize=11)
ax.grid(axis="x", visible=False)
save(fig, "c_qat.svg")

# ---- Slide 4: every encoder on the board ------------------------------------------------------
dev = json.load(open(os.path.join(RES, "b2_encoders_on_board_20261205_135334.json")))
names = {"explore_mcucoder_D2": "mcucoder", "explore_mcu_n16_D2": "mcu_n16", "explore_s222_D2": "s222",
         "explore_s222_dw_D2": "s222_dw", "explore_mcu_s16_n48_D2": "mcu_s16_n48", "qat_s222_D3_b5": "deployed\n(s222 QAT)"}
E = [e for e in dev["encoders"]]
lab = [names[e["tag"]] for e in E]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
cols = [S[0] if e["enc"] == "s222" or e["tag"].startswith("qat") else (S[1] if e["enc"] == "s222_dw" else MUTED) for e in E]
r = axs[0].bar(lab, [e["encode_ms"] / 1000 for e in E], 0.6, color=cols)
for bar, e in zip(r, E):
    axs[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f"{e['encode_ms'] / 1000:.2f} s\n{e['macs'] / 1e6:.1f} M MACs", ha="center", va="bottom", fontsize=10.5, color=INK)
axs[0].set_ylim(0, 4.6)
axs[0].set_title("Encode time per frame on the Nano (s)")
r = axs[1].bar(lab, [e["cycles_per_mac"] for e in E], 0.6, color=cols)
for bar, e in zip(r, E):
    axs[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{e['cycles_per_mac']:.1f}",
                ha="center", va="bottom", fontsize=11, color=INK)
axs[1].set_ylim(0, 26)
axs[1].set_title("CPU cycles per MAC (lower is better)")
for a in axs:
    a.grid(axis="x", visible=False)
    a.tick_params(axis="x", labelsize=11)
fig.tight_layout(w_pad=3)
save(fig, "c_device.svg")

# ---- Slide 5: bitrate control + live latency --------------------------------------------------
sw = json.load(open(os.path.join(RES, "b2_link_sweep_ble_20261121_165608.json")))
sw = sorted(sw, key=lambda d: d["bw"])
fig, ax = plt.subplots(figsize=(6.4, 4.4))
r = ax.bar([str(d["bw"]) for d in sw], [d["k"] for d in sw], 0.6, color=S[0])
for bar, d in zip(r, sw):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"k={int(d['k'])}\n{int(d['payload'])} B",
            ha="center", va="bottom", fontsize=10.5, color=INK)
ax.set_ylim(0, 20)
ax.set_yticks([0, 4, 8, 12, 16])
ax.set_ylabel("channels k")
ax.set_xlabel("BLE budget set on the board (B/s)")
ax.set_title("Bitrate control: channels sent per frame")
ax.grid(axis="x", visible=False)
save(fig, "c_budget.svg")

rows = list(csv.DictReader(open(os.path.join(RES, "b2_live_20261205_140357.csv"))))
parts = [("capture", "capture_ms", MUTED), ("encode (Nano)", "encode_ms", S[0]),
         ("BLE transmit", "transmit_ms", S[1]), ("decode (laptop)", "decode_ms", S[2])]
med = [(n, st.median(float(r[c]) for r in rows), col) for n, c, col in parts]
fig, ax = plt.subplots(figsize=(6.4, 2.3))
left = 0
for n, v, col in med:
    ax.barh([0], [v / 1000], left=left, height=0.5, color=col, edgecolor="white", linewidth=2)
    ax.text(left + v / 2000, 0.38, f"{n}\n{v / 1000:.2f} s" if v > 200 else "", ha="center", va="bottom", fontsize=10.5, color=INK)
    left += v / 1000
ax.text(left + 0.05, 0, f"decode\n{med[3][1]:.0f} ms", ha="left", va="center", fontsize=10.5, color=INK)
ax.set_ylim(-0.4, 1.15)
ax.set_xlim(0, 4.6)
ax.set_yticks([])
ax.set_xlabel("seconds per frame (median of %d live frames, k = 16)" % len(rows))
ax.spines["left"].set_visible(False)
ax.grid(axis="y", visible=False)
save(fig, "c_latency.svg")
print("latency medians:", [(n, round(v)) for n, v, _ in med], "total", round(sum(v for _, v, _ in med)))

# live frame crop from the viewer screenshot (27 Nov, budget 760 B/s -> k = 10)
im = Image.open(os.path.join(RES, "b2_viewer_live_20261127.png")).crop((8, 31, 536, 463))
im.save(os.path.join(HERE, "live_frame.png"))
# progressive strip k = 1, 3, 6, 16 from the Demo 2 grid
g = Image.open(os.path.join(RES, "b2_progressive_170118.png"))
cw, ch = g.width // 4, g.height // 4
tiles = [(0, 0), (2, 0), (1, 1), (3, 3)]
strip = Image.new("RGB", (cw * 4, ch))
for i, (cx, cy) in enumerate(tiles):
    strip.paste(g.crop((cx * cw, cy * ch, (cx + 1) * cw, (cy + 1) * ch)), (i * cw, 0))
strip.save(os.path.join(HERE, "progressive_strip.png"))
print("done")

# ---- 6-page deck: encode time alone (merged on-board + live slide) -----------------------------
fig, ax = plt.subplots(figsize=(6.6, 4.4))
E5 = [e for e in E if not e["tag"].startswith("qat")]
cols5 = [S[0] if e["enc"] == "s222" else (S[1] if e["enc"] == "s222_dw" else MUTED) for e in E5]
r = ax.bar([names[e["tag"]] for e in E5], [e["encode_ms"] / 1000 for e in E5], 0.6, color=cols5)
for bar, e in zip(r, E5):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
            f"{e['encode_ms'] / 1000:.2f} s\n{e['macs'] / 1e6:.1f} M MACs\n{e['cycles_per_mac']:.0f} cyc/MAC",
            ha="center", va="bottom", fontsize=10, color=INK)
ax.set_ylim(0, 5.0)
ax.set_title("Encode time per frame on the Nano (s)")
ax.grid(axis="x", visible=False)
ax.tick_params(axis="x", labelsize=10.5)
save(fig, "c_encode.svg")
print("c_encode done")
