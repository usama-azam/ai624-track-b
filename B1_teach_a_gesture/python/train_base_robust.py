"""Week 3: base model that is robust to how hard a gesture is performed (the "sensor gap" fix).

Measured cause (results/b1_week3_gap.md): live gestures on the Nano were done at about a quarter of the
6DMG intensity (peak dynamic acceleration 0.24 g vs 1.06 g, peak rotation 1.6 vs 7.8 rad/s). The deployed
`wide_qat` model drops from 0.91 to 0.58 on recorded visitors when their motion is scaled to 25 %.

Same plain 1-D CNN, same export format, same firmware code. The only change is one extra augmentation in
pre-training: the motion part of every recording is scaled by a random factor s in [--amp-lo, --amp-hi]
(log-uniform), in physical units:
    acc  -> mean(acc) + s * (acc - mean(acc))     (keeps gravity / the hold, scales the movement)
    gyro -> s * gyro
then the usual normalisation and the existing augmentation of train_base.py.

    python train_base_robust.py --name wide_amp_qat --qat-epochs 30                  # train + export
    python train_base_robust.py --name wide_amp_qat --qat-epochs 30 --to-firmware    # also write model_blob.h
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import b1sim
import data6dmg as D
import train_base as TB
from export_b1 import export, write_c_header
from models import WIDE, GestureCNN, count_params_macs


def amp_scale_raw(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """x [B,6,T] in physical units (acc g, gyro rad/s); s [B,1,1]"""
    acc, gyro = x[:, :3], x[:, 3:]
    m = acc.mean(2, keepdim=True)
    return torch.cat([m + (acc - m) * s, gyro * s], 1)


def train(model, Xraw, y, mean, std, epochs, lr, seed, amp_lo, amp_hi, p_amp, n_classes=D.N_BASE, log_every=10):
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    steps = epochs * int(np.ceil(len(Xraw) / 64))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    Xt, yt = torch.from_numpy(Xraw), torch.from_numpy(y).long()
    mt, st = torch.from_numpy(mean).view(1, 6, 1), torch.from_numpy(std).view(1, 6, 1)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot, n = 0.0, 0
        for s0 in range(0, len(perm), 64):
            idx = perm[s0:s0 + 64]
            xb = Xt[idx]
            u = torch.rand(len(idx), 1, 1, generator=g)
            s = torch.exp(math.log(amp_lo) + u * (math.log(amp_hi) - math.log(amp_lo)))
            keep = (torch.rand(len(idx), 1, 1, generator=g) >= p_amp).float()   # some samples stay unscaled
            s = keep + (1 - keep) * s
            xb = (amp_scale_raw(xb, s) - mt) / st
            logits = model(TB.augment(xb, g))[:, :n_classes]
            loss = F.cross_entropy(logits, yt[idx], label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx); n += len(idx)
        if (ep + 1) % log_every == 0 or ep == epochs - 1:
            print(f"  epoch {ep + 1}/{epochs} loss {tot / n:.4f}")
    with torch.no_grad():
        model.fc.weight[n_classes:].zero_()
        model.fc.bias[n_classes:].zero_()


def amp_norm_np(X: np.ndarray, target: float, gmax: float, acc_ref: float, gyro_ref: float) -> np.ndarray:
    """numpy twin of the intensity normalisation in b1_preprocess (blob version 2). X [N,6,T] physical units."""
    X = X.astype(np.float32).copy()
    m = X[:, :3].mean(2, keepdims=True)
    ea = ((X[:, :3] - m) ** 2).sum(1).mean(1)
    eg = (X[:, 3:] ** 2).sum(1).mean(1)
    inten = np.sqrt(ea / acc_ref ** 2 + eg / gyro_ref ** 2)
    gain = np.clip(target / np.maximum(inten, 1e-6), 1.0 / gmax, gmax).astype(np.float32)[:, None, None]
    X[:, :3] = m + gain * (X[:, :3] - m)
    X[:, 3:] *= gain
    return X


def intensity_np(X: np.ndarray, acc_ref: float, gyro_ref: float) -> np.ndarray:
    m = X[:, :3].mean(2, keepdims=True)
    return np.sqrt(((X[:, :3] - m) ** 2).sum(1).mean(1) / acc_ref ** 2 + (X[:, 3:] ** 2).sum(1).mean(1) / gyro_ref ** 2)


def scaled_seq(x: np.ndarray, s: float) -> np.ndarray:
    """same scaling on a raw [n,6] recording (evaluation through the firmware preprocessing)"""
    x = x.copy()
    m = x[:, :3].mean(0, keepdims=True)
    x[:, :3] = m + (x[:, :3] - m) * s
    x[:, 3:] *= s
    return x


def int8_acc_at_scales(L, d, idx, scales=(1.0, 0.5, 0.35, 0.25, 0.15)) -> dict:
    y = d["y"][idx]
    out = {}
    for s in scales:
        Xq = np.stack([L.preprocess(scaled_seq(D.seq(d, i), s)) for i in idx])
        out[f"{s:.2f}"] = float((L.predict_int8_batch(Xq) == y).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="wide_amp_qat")
    ap.add_argument("--widths", type=str, default="")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--qat-epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp-lo", type=float, default=0.12)
    ap.add_argument("--amp-hi", type=float, default=1.3)
    ap.add_argument("--p-amp", type=float, default=0.8, help="share of training samples that get the amplitude scaling")
    ap.add_argument("--amp-norm", action="store_true",
                    help="per-gesture intensity normalisation in the preprocessing (blob version 2, needs the week-3 firmware)")
    ap.add_argument("--amp-gmax", type=float, default=8.0, help="largest gain (and 1/smallest) of the intensity normalisation")
    ap.add_argument("--init-from", type=str, default="", help="BN-folded state dict to start from (pruned model): QAT fine-tune only")
    ap.add_argument("--pool-per-class", type=int, default=40)
    ap.add_argument("--holdout-val", action="store_true")
    ap.add_argument("--to-firmware", action="store_true")
    a = ap.parse_args()

    d = D.load()
    X = TB.resampled_all(d)                       # [N,6,64] physical units, firmware resampler
    users, y = d["user"], d["y"]
    train_users = [u for u in D.PRETRAIN if not (a.holdout_val and u in D.VAL_USERS)]
    tr = np.isin(users, train_users) & (y < D.N_BASE)
    amp = None
    if a.amp_norm:
        m3 = X[tr][:, :3].mean(2, keepdims=True)
        acc_ref = float(np.sqrt(((X[tr][:, :3] - m3) ** 2).sum(1).mean()))     # RMS movement acceleration (g)
        gyro_ref = float(np.sqrt((X[tr][:, 3:] ** 2).sum(1).mean()))           # RMS rotation rate (rad/s)
        target = float(np.median(intensity_np(X[tr], acc_ref, gyro_ref)))
        amp = (target, a.amp_gmax, acc_ref, gyro_ref)
        print("intensity normalisation: target %.3f gmax %.1f acc_ref %.3f g gyro_ref %.3f rad/s" % amp)
        X = amp_norm_np(X, *amp)
    # normalisation constants: same definition as train_base.py (unscaled training data), so the
    # firmware preprocessing and the meaning of the input scale do not change
    mean = X[tr].transpose(1, 0, 2).reshape(6, -1).mean(1).astype(np.float32)
    std = X[tr].transpose(1, 0, 2).reshape(6, -1).std(1).astype(np.float32) + 1e-6
    Xn = ((X - mean[None, :, None]) / std[None, :, None]).astype(np.float32)

    arch = dict(WIDE)
    if a.widths:
        arch["widths"] = tuple(int(v) for v in a.widths.split(","))
    model = GestureCNN(**arch)
    t0 = time.time()
    if a.init_from:
        sd = torch.load(a.init_from, weights_only=False)
        model.fold_bn()
        model.load_state_dict(sd["state_dict"], strict=False)
        print("initialised from", a.init_from)
    else:
        print(f"training {a.name} {arch} on {len(train_users)} users, {tr.sum()} samples, amp [{a.amp_lo}, {a.amp_hi}] p={a.p_amp}")
        train(model, X[tr], y[tr], mean, std, a.epochs, a.lr, a.seed, a.amp_lo, a.amp_hi, a.p_amp)
        model.fold_bn()
    if a.qat_epochs:
        print("QAT fine-tune")
        model.set_qat(True)
        train(model, X[tr], y[tr], mean, std, a.qat_epochs, a.lr / 10, a.seed + 1, a.amp_lo, a.amp_hi, a.p_amp, log_every=5)
    model.eval()

    vis_base = np.isin(users, D.VISITORS) & (y < D.N_BASE)
    val = np.isin(users, D.VAL_USERS) & (y < D.N_BASE)
    res = dict(name=a.name, arch=arch, qat_epochs=a.qat_epochs, amp_aug=[a.amp_lo, a.amp_hi, a.p_amp], amp_norm=list(amp) if amp else None,
               train_seconds=round(time.time() - t0, 1),
               float_acc_visitors_base=TB.acc_float(model, Xn[vis_base], y[vis_base]),
               float_acc_train=TB.acc_float(model, Xn[tr], y[tr]))
    out = TB.MODELS / a.name
    # calibration + exemplar pool: unscaled training data, as before
    meta = export(model, mean, std, Xn[tr], Xn[tr], y[tr], a.pool_per_class, out, amp_norm=amp)
    torch.save(dict(state_dict=model.state_dict(), arch=arch, norm_mean=mean, norm_std=std, qat=bool(a.qat_epochs)),
               out / "model.pt")
    blob = (out / "model_blob.bin").read_bytes()
    L = b1sim.Learner(blob)
    res["int8_acc_visitors_base_by_amplitude"] = int8_acc_at_scales(L, d, np.where(vis_base)[0])
    res["int8_acc_visitors_base"] = res["int8_acc_visitors_base_by_amplitude"]["1.00"]
    if a.holdout_val:
        res["int8_acc_val_users_by_amplitude"] = int8_acc_at_scales(L, d, np.where(val)[0])
    res["layers"] = count_params_macs(model)
    res["total_params"] = int(sum(r["params"] for r in res["layers"]))
    res["total_macs"] = int(sum(r["macs"] for r in res["layers"]))
    res["blob_bytes"] = meta["blob_bytes"]
    (out / "base_results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "layers"}, indent=2))
    if a.to_firmware:
        write_c_header(blob, TB.FW_HEADER, a.name)
        print("wrote", TB.FW_HEADER)


if __name__ == "__main__":
    main()
