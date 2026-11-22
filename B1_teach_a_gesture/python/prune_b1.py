"""Task 4b: structured channel pruning of the wide model + QAT recovery fine-tune.

L1-norm channel importance on the BN-folded convs; the lowest-norm output channels of
each conv are removed together with the matching input channels of the next layer.
The pruned network is then fine-tuned with int8 fake-quant (QAT) and exported like the
baseline, so the firmware can run it unchanged.

    python prune_b1.py --src wide --keep 0.75 --name pruned75
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from models import GestureCNN

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"


@torch.no_grad()
def prune(model: GestureCNN, keep: float) -> GestureCNN:
    model.fold_bn()
    widths = [max(4, int(round(c.out_channels * keep))) for c in model.convs]
    small = GestureCNN(widths=widths, kernels=model.kernels, strides=model.strides,
                       c_in=model.convs[0].in_channels, n_out=model.fc.out_features).fold_bn()
    prev_keep = torch.arange(model.convs[0].in_channels)
    for i, (src, dst) in enumerate(zip(model.convs, small.convs)):
        imp = src.weight.abs().sum(dim=(1, 2))
        keep_idx = torch.sort(torch.topk(imp, widths[i]).indices).values
        dst.weight.copy_(src.weight[keep_idx][:, prev_keep])
        dst.bias = torch.nn.Parameter(src.bias[keep_idx].clone())
        prev_keep = keep_idx
    small.fc.weight.copy_(model.fc.weight[:, prev_keep])
    small.fc.bias.copy_(model.fc.bias)
    return small


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="wide")
    ap.add_argument("--keep", type=float, default=0.75)
    ap.add_argument("--name", default="pruned75")
    ap.add_argument("--qat-epochs", type=int, default=40)
    ap.add_argument("--to-firmware", action="store_true")
    a = ap.parse_args()
    sd = torch.load(MODELS / a.src / "model.pt", weights_only=False)
    m = GestureCNN(**sd["arch"]); m.fold_bn(); m.load_state_dict(sd["state_dict"])
    small = prune(m, a.keep)
    print("pruned widths", [c.out_channels for c in small.convs])
    out = MODELS / f"_{a.name}_init"; out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=small.state_dict(), arch=small.config()), out / "init.pt")
    cmd = [sys.executable, str(HERE / "train_base.py"), "--name", a.name, "--widths",
           ",".join(str(c.out_channels) for c in small.convs), "--init-from", str(out / "init.pt"),
           "--qat-epochs", str(a.qat_epochs)]
    if a.to_firmware:
        cmd.append("--to-firmware")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
