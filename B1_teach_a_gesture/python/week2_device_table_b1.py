"""B1 Week 2 milestone 5: on-board cost of each replay configuration.
Collects the newest results/b1_device_protocol_<visitor>_s<split>_b<bits>_*.json per configuration (files marked
_WRONG_ are skipped, as are runs with another learning rate than --lr) and writes results/b1_week2_device.md.
    python week2_device_table_b1.py [--lr 0.0003]
"""
import argparse
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent.parent / "results"
SPLIT = {0: "raw", 1: "conv1", 2: "conv2", 3: "conv3", 4: "conv4", 5: "gap"}

ap = argparse.ArgumentParser()
ap.add_argument("--lr", type=float, default=0.0003)
a = ap.parse_args()

best = {}
for f in sorted(RES.glob("b1_device_protocol_*.json")):
    if "WRONG" in f.name:
        continue
    d = json.loads(f.read_text())
    if abs(d["cfg"]["lr"] - a.lr) > 1e-6:
        continue
    best[(d["visitor"], d["cfg"]["split"], d["cfg"]["bits"])] = (f.name, d)

L = ["# B1 Week 2: on-board cost of each replay configuration", "",
     f"Measured on the Nano 33 BLE Sense (64 MHz Cortex-M4F), learning budget 175,104 B, `wide_qat` model, lr {a.lr}. "
     "The board is taught visitor C1's 5 recordings of each of the 6 new gestures (sent over serial), trains itself after "
     "each gesture, then classifies 200 of C1's remaining recordings. The same run on the host DLL gives the agreement "
     "column (same C code). Built by `python/week2_device_table_b1.py`.", "",
     "| configuration | replay slots | trained params | train time per gesture (s) | of which prefix / fwd+bwd (s) "
     "| inference (ms) | balanced acc, board | old / taught | twist mirror | balanced acc, host | board = host | SRAM free after (B) | file |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for (v, s, b), (fn, d) in sorted(best.items(), key=lambda kv: (kv[0][1], -kv[0][2])):
    tr = d["device_train"]
    tot = np.array([float(t["total_ms"]) for t in tr]) / 1000
    pre = np.mean([float(t["prefix_ms"]) for t in tr]) / 1000
    fb = np.mean([float(t["fwd_bwd_ms"]) for t in tr]) / 1000
    p = d["device_plan"]
    L.append(f"| {SPLIT[s]}, {b}-bit ({v}) | {p.get('capacity')} | {p.get('n_trainable')} | {tot.mean():.1f} "
             f"(min {tot.min():.1f}, max {tot.max():.1f}) | {pre:.1f} / {fb:.1f} | {d['device_infer_us_mean'] / 1000:.1f} "
             f"| {d['device_metrics']['balanced_acc']:.3f} | {d['device_metrics']['old_acc']:.2f} / {d['device_metrics']['taught_acc']:.2f} "
             f"| {d['device_metrics']['twist_mirror_confusion']:.2f} | {d['host_metrics']['balanced_acc']:.3f} "
             f"| {100 * d['pred_agreement']:.1f} % | {d['mem_after'].get('free_now')} | `{fn}` |")
L += ["", "Training time is the board's own timer (DWT cycle counter / micros) for `b1_train_class` (60 SGD steps of "
      "4 new + 12 replayed samples, plus adding the new samples to the buffer). \"prefix\" is the frozen int8 part "
      "of the network run on the new samples; fwd+bwd is the float training of the layers after the split. "
      "Free SRAM is the same for every configuration because the learner works inside one static 175,104 B arena; "
      "only how the arena is divided changes (replay slots vs trainable weights). Firmware: 355,856 B flash, "
      "241,016 B static RAM. One visitor, 200 test recordings: compare configurations here only for cost; "
      "accuracy across all 7 visitors is in `b1_week2_curves.md`.",
      "",
      "The first board run on 2026-12-05 (`b1_device_protocol_C1_s3_b4_20261205_125844.json`, balanced 0.776, twist "
      "mirror confusion 0.56) used lr 0.001 instead of the firmware and sweep value 0.0003; `device_protocol.py` now "
      "defaults to 0.0003, and this table only lists runs at the chosen lr.", ""]
(RES / "b1_week2_device.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
