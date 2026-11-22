"""Task 1: pre-train the plain 1-D CNN on the 14 base gestures (14 pre-training users),
fold BN, quantise to int8 (PTQ, or QAT with --qat-epochs), export the firmware blob and
report host accuracy of the float model and of the exact int8 firmware path.

    python train_base.py --name wide                 # baseline (PTQ)
    python train_base.py --name narrow --arch narrow --qat-epochs 20
    python train_base.py --name wide --to-firmware   # also writes firmware/.../model_blob.h
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import b1sim
import data6dmg as D
from export_b1 import export, write_c_header
from models import NARROW, WIDE, GestureCNN, count_params_macs

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"
FW_HEADER = HERE.parent / "firmware" / "b1_gesture" / "src" / "b1" / "model_blob.h"


def resampled_all(d: dict, T: int = 64) -> np.ndarray:
    cache = D.CACHE.with_name(f"6dmg_right_res{T}.npy")
    if cache.exists():
        return np.load(cache)
    X = np.stack([b1sim.resample(D.seq(d, i), T) for i in range(len(d["y"]))]).astype(np.float32)
    np.save(cache, X)
    return X


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """time stretch/shift, amplitude, per-channel gain/offset, noise (normalised domain)."""
    B, C, T = x.shape
    stretch = 0.85 + 0.3 * torch.rand(B, 1, generator=g)
    shift = (torch.rand(B, 1, generator=g) - 0.5) * 8.0
    t = torch.arange(T).float().view(1, T)
    src = ((t - (T - 1) / 2) * stretch + (T - 1) / 2 + shift).clamp(0, T - 1)
    i0 = src.floor().long(); i1 = (i0 + 1).clamp(max=T - 1); a = (src - i0.float()).unsqueeze(1)
    x = torch.gather(x, 2, i0.unsqueeze(1).expand(B, C, T)) * (1 - a) + torch.gather(x, 2, i1.unsqueeze(1).expand(B, C, T)) * a
    x = x * (0.8 + 0.4 * torch.rand(B, 1, 1, generator=g)) * (0.9 + 0.2 * torch.rand(B, C, 1, generator=g))
    x = x + 0.15 * torch.randn(B, C, 1, generator=g) + 0.05 * torch.randn(B, C, T, generator=g)
    return x


def train(model, X, y, epochs, lr, seed, n_classes=D.N_BASE, log_every=10):
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    steps = epochs * int(np.ceil(len(X) / 64))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y).long()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot, n = 0.0, 0
        for s in range(0, len(perm), 64):
            idx = perm[s:s + 64]
            # loss only over the base classes: the unused head rows (future gestures)
            # must receive no gradient at all (label smoothing over masked logits blew them up)
            logits = model(augment(Xt[idx], g))[:, :n_classes]
            loss = F.cross_entropy(logits, yt[idx], label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx); n += len(idx)
        if (ep + 1) % log_every == 0 or ep == epochs - 1:
            print(f"  epoch {ep + 1}/{epochs} loss {tot / n:.4f}")
    with torch.no_grad():   # rows for not-yet-taught gestures start empty
        model.fc.weight[n_classes:].zero_()
        model.fc.bias[n_classes:].zero_()


@torch.no_grad()
def acc_float(model, X, y, n_classes=D.N_BASE):
    model.eval()
    logits = model(torch.from_numpy(X))[:, :n_classes]
    return float((logits.argmax(1).numpy() == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="wide")
    ap.add_argument("--arch", default="wide", choices=["wide", "narrow"])
    ap.add_argument("--widths", type=str, default="", help="override widths, e.g. 16,24,32,48")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--qat-epochs", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool-per-class", type=int, default=40)
    ap.add_argument("--holdout-val", action="store_true", help="train on 12 users, report on VAL_USERS")
    ap.add_argument("--to-firmware", action="store_true")
    ap.add_argument("--init-from", type=str, default="", help="state dict to start from (e.g. pruned model)")
    args = ap.parse_args()

    d = D.load()
    X = resampled_all(d)
    users, y = d["user"], d["y"]
    train_users = [u for u in D.PRETRAIN if not (args.holdout_val and u in D.VAL_USERS)]
    tr = np.isin(users, train_users) & (y < D.N_BASE)
    norm_mean = X[tr].transpose(1, 0, 2).reshape(6, -1).mean(1).astype(np.float32)
    norm_std = X[tr].transpose(1, 0, 2).reshape(6, -1).std(1).astype(np.float32) + 1e-6
    Xn = ((X - norm_mean[None, :, None]) / norm_std[None, :, None]).astype(np.float32)

    arch = dict(WIDE if args.arch == "wide" else NARROW)
    if args.widths:
        arch["widths"] = tuple(int(v) for v in args.widths.split(","))
    model = GestureCNN(**arch)
    t0 = time.time()
    if args.init_from:
        sd = torch.load(args.init_from)
        model.fold_bn()
        model.load_state_dict(sd["state_dict"], strict=False)
        print("initialised from", args.init_from)
    else:
        print(f"training {args.name} {arch} on {len(train_users)} users, {tr.sum()} samples")
        train(model, Xn[tr], y[tr], args.epochs, args.lr, args.seed)
        model.fold_bn()
    if args.qat_epochs:
        print("QAT fine-tune")
        model.set_qat(True)
        train(model, Xn[tr], y[tr], args.qat_epochs, args.lr / 10, args.seed + 1, log_every=5)
    model.eval()

    vis_base = np.isin(users, D.VISITORS) & (y < D.N_BASE)
    val = np.isin(users, D.VAL_USERS) & (y < D.N_BASE)
    res = dict(name=args.name, arch=arch, qat_epochs=args.qat_epochs, train_seconds=round(time.time() - t0, 1),
               float_acc_visitors_base=acc_float(model, Xn[vis_base], y[vis_base]),
               float_acc_train=acc_float(model, Xn[tr], y[tr]))
    if args.holdout_val:
        res["float_acc_val_users"] = acc_float(model, Xn[val], y[val])

    out = MODELS / args.name
    meta = export(model, norm_mean, norm_std, Xn[tr], Xn[tr], y[tr], args.pool_per_class, out)
    torch.save(dict(state_dict=model.state_dict(), arch=arch, norm_mean=norm_mean, norm_std=norm_std,
                    qat=bool(args.qat_epochs)), out / "model.pt")
    blob = (out / "model_blob.bin").read_bytes()

    # exact firmware int8 path on the host: preprocess raw sequences with the C code
    L = b1sim.Learner(blob)
    vis_idx = np.where(vis_base)[0]
    Xq = np.stack([L.preprocess(D.seq(d, i)) for i in vis_idx])
    pred = L.predict_int8_batch(Xq)
    res["int8_acc_visitors_base"] = float((pred == y[vis_idx]).mean())
    res["layers"] = count_params_macs(model)
    res["total_params"] = int(sum(r["params"] for r in res["layers"]))
    res["total_macs"] = int(sum(r["macs"] for r in res["layers"]))
    res["blob_bytes"] = meta["blob_bytes"]
    res["full_training_bytes_sgd_momentum"] = 12 * res["total_params"]
    (out / "base_results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "layers"}, indent=2))
    for r in res["layers"]:
        print(f"  {r['layer']:6s} params {r['params']:6d}  MACs {r['macs']:7d}  act_out {r['act_out']}")
    if args.to_firmware:
        write_c_header(blob, FW_HEADER, args.name)
        print("wrote", FW_HEADER)


if __name__ == "__main__":
    main()
