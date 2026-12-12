"""Week 2 "full evaluation": every model, every required k (1, 3, 6, min(12,N), N), every quality metric.

Reads the metrics.json written by the training kernels (Kodak 24, payload bpp without headers) and, if present,
the newest results/b2_encoders_on_board_*.json (device metrics measured on the Nano by measure_encoders.py).

    python week2_tables.py          -> results/b2_week2_full_eval.md
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "results" / "b2_week2_full_eval.md"

GROUPS = [
    ("Encoder exploration (Week 1 models, all with decoder D2, 15k steps)", "stage1",
     ["explore_mcucoder_D2", "explore_mcu_n16_D2", "explore_s222_D2", "explore_s222_dw_D2", "explore_mcu_s16_n48_D2",
      "explore_mcu_gdn_D2"]),
    ("CNN decoder-capacity ablation (s222 encoder, 20k steps each)", "stage2",
     ["decab_s222_D1", "decab_s222_D2", "decab_s222_D3", "decab_s222_D4"]),
    ("Final configuration (s222 + D3, 60k steps) and alternative decoder (Swin, same frozen latent)", "stage2",
     ["final_s222_D3", "alt_s222_swin"]),
]
STRIDE = {"mcu_s16_n48": 16}


def cam_bytes_per_ch(enc, bits):
    s = STRIDE.get(enc, 8)
    return math.ceil((144 // s) * (176 // s) * bits / 8)


def rows_for(m, kodak):
    N = max(r["k"] for r in kodak)
    ks = sorted({1, 3, 6, min(12, N), N})
    by = {r["k"]: r for r in kodak}
    cb = cam_bytes_per_ch(m["enc"], m["bits"])
    out = []
    for k in ks:
        r = by[k]
        out.append(f"| {k} | {r['mse']:.1f} | {r['psnr']:.2f} | {r['ms_ssim']:.4f} | {r['lpips']:.4f} | {r['bpp']:.3f} | "
                   f"{r['bytes']:.0f} | {k * cb} |")
    return out


def main():
    L = ["# B2 Week 2: full evaluation of all models\n",
         "Kodak 24 (768×512), never used for training. bpp and bytes are payload only (no BLE headers). "
         "`bytes/Kodak` = payload for one Kodak image; `bytes/frame` = payload for one 176×144 camera frame "
         "(what the Nano actually sends). LPIPS uses the AlexNet backbone (lower is better).\n",
         "Required prefixes: k = 1, 3, 6, min(12, N), N.\n"]
    hdr = ["| k | MSE | PSNR dB | MS-SSIM | LPIPS | bpp | bytes/Kodak | bytes/frame |", "|---|---|---|---|---|---|---|---|"]
    for title, stage, names in GROUPS:
        L.append(f"## {title}\n")
        for n in names:
            f = RUNS / stage / "b2_out" / n / "metrics.json"
            if not f.exists():
                continue
            m = json.loads(f.read_text())
            extra = f", decoder params {m['dec_params'] / 1e6:.2f} M" if "dec_params" in m else ""
            L += [f"**{n}** (encoder {m['enc']}, decoder {m['dec']}, {m['bits']}-bit latent, {m['steps']} steps{extra})\n"]
            L += hdr + rows_for(m, m["kodak"]) + [""]
    L.append("## QAT of the final model (before = int8 PTQ of the float model, after = QAT fine-tune)\n")
    for b in (4, 5, 6):
        f = RUNS / "stage2" / "b2_out" / f"qat_s222_D3_b{b}" / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        for part in ("before_ptq", "after_qat"):
            L += [f"**qat_s222_D3_b{b}: {part.replace('_', ' ')}**" + (" (deployed)" if b == 5 and part == "after_qat" else "") + "\n"]
            L += hdr + rows_for(m, m[part]) + [""]
    boards = sorted((ROOT / "results").glob("b2_encoders_on_board_*.json"))
    if boards:
        d = json.loads(boards[-1].read_text())
        L += [f"## Device metrics measured on the Nano ({boards[-1].name})\n",
              "Full firmware each time (camera + encoder + BLE). Encode time = fast kernel, I-cache on, best of 2.\n",
              "| encoder | N | params (int8 weight bytes) | MACs | ring SRAM B | flash B | static RAM B | peak RAM used B | RAM free B | encode ms | cycles/MAC | codes identical |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in d["encoders"] + ([d["restored"]] if d.get("restored") else []):
            b = r["build"]; mem = r.get("mem") or {}
            free = mem.get("free_now", "-")
            peak = (mem["data_bss"] + mem["heap_peak"] + mem["main_stack_peak"]) if "data_bss" in mem else "-"
            L.append(f"| {r['tag']} | {r['N']} | {r['weight_bytes']} | {r['macs'] / 1e6:.2f} M | {r['ring_bytes']} | "
                     f"{b['flash_bytes']} | {b['static_ram_bytes']} | {peak} | {free} | {r.get('encode_ms', '-')} | "
                     f"{r.get('cycles_per_mac', '-')} | {r.get('agreement', '-')} |")
        L.append("\nmcu_gdn is not in this table: GDN (division + square root per pixel) has no int8 kernel.\n")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
