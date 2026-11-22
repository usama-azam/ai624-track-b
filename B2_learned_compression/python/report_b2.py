"""Tables + rate-distortion plots from the Kaggle results (results_stage1.json / results_stage2.json).

    python report_b2.py --runs ../runs
Writes results/b2_report.md and results/figs/*.png
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results"


def load(runs: Path) -> dict:
    res = {}
    for f in glob.glob(str(runs / "**" / "results_stage*.json"), recursive=True):
        res.update(json.load(open(f)))
    return res


def rd_plot(curves: dict, metric: str, path: Path, title: str, jpeg=None):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, rows in curves.items():
        ax.plot([r["bpp"] for r in rows], [r[metric] for r in rows], marker="o", ms=3, label=name)
    if jpeg:
        ax.plot([r["bpp"] for r in jpeg], [r[metric] for r in jpeg], "k--", marker="s", ms=3, label="JPEG")
    ax.set_xlabel("payload bits per pixel"); ax.set_ylabel(metric); ax.set_title(title); ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE.parent / "runs"))
    a = ap.parse_args()
    res = load(Path(a.runs))
    OUT.mkdir(exist_ok=True); figs = OUT / "figs"; figs.mkdir(exist_ok=True)
    L = ["# B2 results (Kodak, 24 images; payload bpp excludes headers)\n"]
    jpeg = res.get("jpeg")
    if jpeg:
        L += ["## JPEG reference\n", "| quality | bpp | PSNR | MS-SSIM | LPIPS |", "|---|---|---|---|---|"]
        L += [f"| {r['quality']} | {r['bpp']:.3f} | {r['psnr']:.2f} | {r.get('ms_ssim', 0):.4f} | {r.get('lpips', 0):.4f} |" for r in jpeg]

    ex = {k: v for k, v in res.items() if k.startswith("explore_")}
    if ex:
        L += ["\n## Encoder exploration (all with CNN decoder D2, same schedule)\n",
              "| encoder | N | stride | enc params | MACs @QCIF | stream SRAM | deployable | PSNR k=1 | k=3 | k=6 | k=N | bpp k=N | LPIPS k=N |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in ex.items():
            d, s = v["device"], v["summary"]
            L.append(f"| {v['enc']} | {d['N']} | {d['stride']} | {d['enc_params']} | {d['enc_macs_qcif'] / 1e6:.2f}M | "
                     f"{d['stream_sram']} | {d['deployable']} | {s['psnr_k1']} | {s['psnr_k3']} | {s['psnr_k6']} | "
                     f"{s[[x for x in s if x.startswith('psnr_k')][-1]]} | {s['bpp_full']} | {s['lpips_full']} |")
        for metric in ("psnr", "ms_ssim", "lpips"):
            rd_plot({v["enc"]: v["kodak"] for v in ex.values()}, metric, figs / f"b2_explore_{metric}.png",
                    f"Encoder exploration ({metric})", jpeg)

    dec = {k: v for k, v in res.items() if k.startswith("decab_")}
    if dec:
        L += ["\n## CNN decoder-capacity ablation (encoder arch, latent, payload fixed)\n",
              "| decoder | params | k=1 | k=3 | k=6 | k=12 | k=N | LPIPS k=N |", "|---|---|---|---|---|---|---|---|"]
        for k, v in sorted(dec.items()):
            s = v["summary"]
            L.append(f"| {v['dec']} | {v['dec_params'] / 1e6:.2f}M | {s['psnr_k1']} | {s['psnr_k3']} | {s['psnr_k6']} | "
                     f"{s['psnr_k12']} | {s[[x for x in s if x.startswith('psnr_k')][-1]]} | {s['lpips_full']} |")
        for metric in ("psnr", "ms_ssim", "lpips"):
            rd_plot({v["dec"]: v["kodak"] for v in dec.values()}, metric, figs / f"b2_decoders_{metric}.png",
                    f"Decoder capacity ({metric})", jpeg)
        # gain over D1 per k
        names = sorted(dec)
        if len(names) >= 2:
            fig, ax = plt.subplots(figsize=(6, 3.8))
            base = {r["k"]: r["psnr"] for r in dec[names[0]]["kodak"]}
            for n in names[1:]:
                ax.plot([r["k"] for r in dec[n]["kodak"]], [r["psnr"] - base[r["k"]] for r in dec[n]["kodak"]], marker="o", label=dec[n]["dec"])
            ax.set_xlabel("channels sent k"); ax.set_ylabel("PSNR gain over D1 (dB)"); ax.grid(alpha=.3); ax.legend()
            fig.tight_layout(); fig.savefig(figs / "b2_decoder_gain_vs_k.png", dpi=150); plt.close(fig)

    fin = {k: v for k, v in res.items() if k.startswith(("final_", "alt_"))}
    if fin:
        L += ["\n## Final configuration and alternative decoder (same frozen latent)\n",
              "| model | decoder | params | k=1 | k=3 | k=6 | k=N | MS-SSIM k=N | LPIPS k=N |", "|---|---|---|---|---|---|---|---|---|"]
        for k, v in fin.items():
            s = v["summary"]
            L.append(f"| {k} | {v['dec']} | {v['dec_params'] / 1e6:.2f}M | {s['psnr_k1']} | {s['psnr_k3']} | {s['psnr_k6']} | "
                     f"{s[[x for x in s if x.startswith('psnr_k')][-1]]} | {s['ms_ssim_full']} | {s['lpips_full']} |")
        for metric in ("psnr", "ms_ssim", "lpips"):
            rd_plot({k: v["kodak"] for k, v in fin.items()}, metric, figs / f"b2_final_alt_{metric}.png", f"Final vs alternative decoder ({metric})", jpeg)

    q = {k: v for k, v in res.items() if k.startswith("qat_")}
    if q:
        L += ["\n## QAT (immediately before = int8 fake-quant PTQ of the final model; after = QAT fine-tune)\n",
              "| run | latent bits | before k=1 | before k=N | after k=1 | after k=N | bpp k=N |", "|---|---|---|---|---|---|---|"]
        for k, v in q.items():
            b, af = v["summary_before"], v["summary_after"]
            kn = [x for x in b if x.startswith("psnr_k")][-1]
            L.append(f"| {k} | {v['bits']} | {b['psnr_k1']} | {b[kn]} | {af['psnr_k1']} | {af[kn]} | {af['bpp_full']} |")
        rd_plot({f"{v['bits']}-bit after QAT": v["after_qat"] for v in q.values()} |
                {f"{v['bits']}-bit before": v["before_ptq"] for v in q.values()}, "psnr", figs / "b2_qat_psnr.png", "QAT", jpeg)
    (OUT / "b2_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT / "b2_report.md")


if __name__ == "__main__":
    main()
