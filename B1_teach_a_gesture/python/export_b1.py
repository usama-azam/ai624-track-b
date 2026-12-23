"""Quantise a trained GestureCNN to the firmware's int8 scheme and write the model blob.

Blob layout (little endian, every field padded to 4 bytes) must match
b1_model_parse() in firmware/b1_gesture/src/b1/b1_learner.c.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch

from data6dmg import GESTURES, N_BASE

MAGIC_HEAD = 0x4D4E3142
MAGIC_TAIL = 0x444E4531
NAME_LEN = 16


class Blob:
    def __init__(self):
        self.parts: list[bytes] = []

    def add(self, b: bytes):
        pad = (-len(b)) % 4
        self.parts.append(b + b"\0" * pad)

    def u32(self, *v):
        for x in v:
            self.add(struct.pack("<I", int(x)))

    def i32(self, *v):
        for x in v:
            self.add(struct.pack("<i", int(x)))

    def f32(self, *v):
        for x in v:
            self.add(struct.pack("<f", float(x)))

    def arr(self, a: np.ndarray, dtype):
        self.add(np.ascontiguousarray(a, dtype=dtype).tobytes())

    def bytes(self) -> bytes:
        return b"".join(self.parts)


def asym_params(lo: float, hi: float) -> tuple[float, int]:
    lo, hi = min(lo, 0.0), max(hi, 1e-6)
    s = (hi - lo) / 255.0
    zp = int(np.clip(np.round(-128 - lo / s), -128, 127))
    return float(s), zp


@torch.no_grad()
def calibrate(model, X: np.ndarray, pct: float = 99.99) -> list[tuple[float, float]]:
    """Returns (lo, hi) for the input and every post-ReLU conv output."""
    model.eval()
    if model.qat:   # QAT already learned the ranges
        return [(float(a.lo), float(a.hi)) for a in model.aq]
    x = torch.from_numpy(X).float()
    ranges = [(float(np.percentile(X, 100 - pct)), float(np.percentile(X, pct)))]
    for conv in model.convs:
        x = torch.relu(torch.nn.functional.conv1d(x, conv.weight, conv.bias, conv.stride, conv.padding))
        ranges.append((0.0, float(np.percentile(x.numpy(), pct))))
    return ranges


@torch.no_grad()
def herding_order(feats: np.ndarray, m: int) -> list[int]:
    """iCaRL herding: greedily pick samples whose running mean tracks the class mean."""
    mu = feats.mean(0)
    chosen, acc = [], np.zeros_like(mu)
    for k in range(1, min(m, len(feats)) + 1):
        cand = ((mu - (acc + feats) / k) ** 2).sum(1)
        cand[chosen] = np.inf
        j = int(np.argmin(cand))
        chosen.append(j)
        acc += feats[j]
    return chosen


@torch.no_grad()
def export(model, norm_mean, norm_std, X_calib_norm: np.ndarray, pool_X_norm: np.ndarray, pool_y: np.ndarray,
           pool_per_class: int, out_dir: Path, amp_norm: tuple | None = None) -> dict:
    """model must be BN-folded. X are normalised float inputs [N,6,64]."""
    model.eval()
    assert model.folded
    T = X_calib_norm.shape[-1]
    C = X_calib_norm.shape[1]
    ranges = calibrate(model, X_calib_norm)
    # input: asymmetric; post-ReLU tensors: lo=0 -> zp=-128, s=hi/255
    acts = [asym_params(*ranges[0])] + [(max(hi, 1e-6) / 255.0, -128) for (_, hi) in ranges[1:]]

    b = Blob()
    n_conv = len(model.convs)
    # blob version 2 = version 1 + (amp_target, amp_gmax, amp_acc_ref, amp_gyro_ref) after the normalisation
    # constants: per-gesture intensity normalisation in b1_preprocess (train_base_robust.py --amp-norm)
    b.u32(MAGIC_HEAD, 2 if amp_norm else 1, n_conv, T, C, model.fc.out_features, N_BASE)
    b.f32(acts[0][0]); b.i32(acts[0][1])
    b.arr(norm_mean, "<f4"); b.arr(norm_std, "<f4")
    if amp_norm:
        b.f32(*amp_norm)
    layer_info = []
    for i, conv in enumerate(model.convs):
        w = conv.weight.numpy().astype(np.float64)
        bias = conv.bias.numpy().astype(np.float64)
        s_in, zp_in = acts[i]
        s_out, zp_out = acts[i + 1]
        s_w = np.maximum(np.abs(w).reshape(w.shape[0], -1).max(1), 1e-8) / 127.0
        w_q = np.clip(np.round(w / s_w[:, None, None]), -127, 127).astype(np.int8)
        b_q = np.round(bias / (s_in * s_w)).astype(np.int64) - zp_in * w_q.reshape(w.shape[0], -1).sum(1)
        mult = s_in * s_w / s_out
        b.u32(conv.in_channels, conv.out_channels, conv.kernel_size[0], conv.stride[0], conv.padding[0], 1)
        b.i32(zp_in, zp_out); b.f32(s_in, s_out)
        b.arr(w_q, np.int8); b.arr(b_q, "<i4"); b.arr(s_w, "<f4"); b.arr(mult, "<f4"); b.arr(bias, "<f4")
        layer_info.append(dict(s_in=s_in, zp_in=zp_in, s_out=s_out, zp_out=zp_out))
    # dense
    w = model.fc.weight.numpy().astype(np.float64)
    s_w = np.maximum(np.abs(w).max(1), 1e-8) / 127.0
    w_q = np.clip(np.round(w / s_w[:, None]), -127, 127).astype(np.int8)
    s_in, zp_in = acts[-1]
    b.u32(w.shape[1], w.shape[0]); b.i32(zp_in); b.f32(s_in)
    b.arr(w_q, np.int8); b.arr(s_w, "<f4"); b.arr(model.fc.bias.numpy(), "<f4")
    names = b"".join(n.encode()[:NAME_LEN - 1].ljust(NAME_LEN, b"\0") for n in GESTURES)
    b.add(names)
    # exemplar pool in herding order (per class), quantised with the input scheme
    feats = model.features(torch.from_numpy(pool_X_norm).float()).numpy()
    sel_idx, sel_lab = [], []
    for c in range(N_BASE):
        idx = np.where(pool_y == c)[0]
        order = herding_order(feats[idx], pool_per_class)
        sel_idx += idx[order].tolist(); sel_lab += [c] * len(order)
    s0, zp0 = acts[0]
    pool_q = np.clip(np.round(pool_X_norm[sel_idx] / s0) + zp0, -128, 127).astype(np.int8)
    b.u32(len(sel_idx)); b.arr(np.array(sel_lab, np.uint8), np.uint8); b.arr(pool_q, np.int8)
    b.u32(MAGIC_TAIL)
    blob = b.bytes()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model_blob.bin").write_bytes(blob)
    meta = dict(blob_bytes=len(blob), n_pool=len(sel_idx), pool_per_class=pool_per_class,
                input=dict(scale=acts[0][0], zp=acts[0][1]), layers=layer_info, ranges=ranges,
                config=model.config(), amp_norm=list(amp_norm) if amp_norm else None)
    (out_dir / "export.json").write_text(json.dumps(meta, indent=2))
    return meta


def write_c_header(blob: bytes, path: Path, tag: str) -> None:
    """Emit an aligned const array the firmware parses in place from flash."""
    lines = [f"// generated by export_b1.py ({tag}) - do not edit", "#pragma once", "#include <stdint.h>",
             f"#define B1_MODEL_TAG \"{tag}\"",
             f"#define B1_MODEL_BLOB_LEN {len(blob)}u",
             "__attribute__((aligned(4))) static const uint8_t B1_MODEL_BLOB[] = {"]
    for i in range(0, len(blob), 24):
        lines.append("  " + ",".join(f"0x{v:02x}" for v in blob[i:i + 24]) + ",")
    lines.append("};")
    path.write_text("\n".join(lines) + "\n")
