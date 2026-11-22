"""Plain 1-D CNN for B1 (strided convs, BN, ReLU, global average pool, one dense layer).

No depthwise-separable blocks, recurrence or attention, as the brief requires.
Fake-quant (QAT) support mirrors the firmware's int8 scheme:
  weights per-output-channel symmetric int8, activations per-tensor asymmetric int8.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

WIDE = dict(widths=(16, 24, 32, 48), kernels=(5, 5, 3, 3), strides=(2, 2, 2, 1))
NARROW = dict(widths=(12, 16, 24, 32), kernels=(5, 5, 3, 3), strides=(2, 2, 2, 1))
N_OUT = 20


def fake_quant_weight(w: torch.Tensor) -> torch.Tensor:
    s = w.detach().abs().flatten(1).amax(1).clamp_min(1e-8) / 127.0
    s = s.view(-1, *([1] * (w.dim() - 1)))
    q = torch.clamp(torch.round(w / s), -127, 127) * s
    return w + (q - w).detach()


class ActQuant(nn.Module):
    """EMA-tracked asymmetric int8 fake quant (used only when qat=True)."""

    def __init__(self, relu: bool):
        super().__init__()
        self.relu = relu
        self.register_buffer("lo", torch.tensor(0.0))
        self.register_buffer("hi", torch.tensor(1.0))
        self.register_buffer("init", torch.tensor(0))
        self.enabled = False

    def forward(self, x):
        if not self.enabled:
            return x
        if self.training:
            lo = torch.tensor(0.0, device=x.device) if self.relu else x.detach().min()
            hi = x.detach().max()
            if int(self.init) == 0:
                self.lo.copy_(lo); self.hi.copy_(hi); self.init.fill_(1)
            else:
                self.lo.mul_(0.99).add_(0.01 * lo); self.hi.mul_(0.99).add_(0.01 * hi)
        s = (self.hi - self.lo).clamp_min(1e-6) / 255.0
        zp = torch.round(-128 - self.lo / s)
        q = (torch.clamp(torch.round(x / s) + zp, -128, 127) - zp) * s
        return x + (q - x).detach()


class GestureCNN(nn.Module):
    def __init__(self, widths=(16, 24, 32, 48), kernels=(5, 5, 3, 3), strides=(2, 2, 2, 1),
                 c_in: int = 6, n_out: int = N_OUT):
        super().__init__()
        self.widths, self.kernels, self.strides = tuple(widths), tuple(kernels), tuple(strides)
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.aq = nn.ModuleList([ActQuant(relu=False)])
        cin = c_in
        for w, k, s in zip(widths, kernels, strides):
            self.convs.append(nn.Conv1d(cin, w, k, s, k // 2, bias=False))
            self.bns.append(nn.BatchNorm1d(w))
            self.aq.append(ActQuant(relu=True))
            cin = w
        self.fc = nn.Linear(cin, n_out)
        self.qat = False
        self.folded = False

    def set_qat(self, on: bool):
        self.qat = on
        for a in self.aq:
            a.enabled = on

    def features(self, x):
        x = self.aq[0](x)
        for i, conv in enumerate(self.convs):
            w = fake_quant_weight(conv.weight) if self.qat else conv.weight
            if self.folded:
                x = F.conv1d(x, w, conv.bias, conv.stride, conv.padding)
            else:
                x = F.conv1d(x, w, None, conv.stride, conv.padding)
                x = self.bns[i](x)
            x = self.aq[i + 1](F.relu(x))
        return x.mean(-1)

    def forward(self, x):
        g = self.features(x)
        w = fake_quant_weight(self.fc.weight) if self.qat else self.fc.weight
        return F.linear(g, w, self.fc.bias)

    @torch.no_grad()
    def fold_bn(self) -> "GestureCNN":
        """Fold BN into conv weights/bias in place (call before export / QAT fine-tune)."""
        if self.folded:
            return self
        for conv, bn in zip(self.convs, self.bns):
            g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            conv.weight.mul_(g.view(-1, 1, 1))
            conv.bias = nn.Parameter(bn.bias - bn.running_mean * g)
        self.folded = True
        return self

    def config(self) -> dict:
        return dict(widths=self.widths, kernels=self.kernels, strides=self.strides)


def count_params_macs(model: GestureCNN, T: int = 64) -> list[dict]:
    rows, L, cin = [], T, model.convs[0].in_channels
    for i, conv in enumerate(model.convs):
        k, s, p = conv.kernel_size[0], conv.stride[0], conv.padding[0]
        lo = (L + 2 * p - k) // s + 1
        params = conv.out_channels * cin * k + conv.out_channels
        rows.append(dict(layer=f"conv{i + 1}", cin=cin, cout=conv.out_channels, k=k, stride=s,
                         len_out=lo, params=params, macs=lo * conv.out_channels * cin * k,
                         act_out=conv.out_channels * lo))
        L, cin = lo, conv.out_channels
    rows.append(dict(layer="gap", cin=cin, cout=cin, k=0, stride=0, len_out=1, params=0, macs=cin * L, act_out=cin))
    rows.append(dict(layer="dense", cin=cin, cout=model.fc.out_features, k=0, stride=0, len_out=1,
                     params=cin * model.fc.out_features + model.fc.out_features,
                     macs=cin * model.fc.out_features, act_out=model.fc.out_features))
    return rows
