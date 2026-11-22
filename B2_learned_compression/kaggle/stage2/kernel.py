from __future__ import annotations

import subprocess, sys, glob, os
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lpips", "pytorch_msssim"], check=False)
def _find_dir(pattern):
    hits = glob.glob(pattern, recursive=True)
    return os.path.dirname(hits[0]) if hits else None
TRAIN_DIR = _find_dir("/kaggle/input/**/DIV2K_train_HR/*.png")
KODAK_DIR = _find_dir("/kaggle/input/**/kodim01.png")
print("train:", TRAIN_DIR, "kodak:", KODAK_DIR, flush=True)

# ---- b2lib.py ----
"""B2 learned compression library (MCUCoder-style, progressive / ordered latent).

camera -> MCU encoder (int8) -> latent (N ordered channels, b-bit) -> BLE -> host decoder

Ordered channels come from tail-drop training: for every sample a prefix length k in
1..N is drawn and channels k..N-1 are zeroed, so z[:, :k] alone must reconstruct the
image and every extra channel refines it. Sending fewer channels = lower bitrate,
no re-encoding.

This file is self-contained (torch, torchvision, PIL, numpy; optional pytorch_msssim,
lpips) so it can be concatenated into a Kaggle kernel.
"""

import io
import math
import os
import random
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# encoders (all deployable with the firmware's int8 conv2d unless noted)
# layer = (cin, cout, k, stride, pad, act, groups)   act in {relu, none, gdn}
# ----------------------------------------------------------------------------
ENCODERS: dict[str, list[tuple]] = {
    # MCUCoder reference encoder (7x7/2, 5x5/4, 3x3/1), 12 channels at 1/8
    "mcucoder": [(3, 16, 7, 2, 3, "relu", 1), (16, 16, 5, 4, 1, "relu", 1), (16, 12, 3, 1, 1, "none", 1)],
    # same trunk, more channels of the same size (finer rate steps, more total rate)
    "mcu_n16": [(3, 16, 7, 2, 3, "relu", 1), (16, 16, 5, 4, 1, "relu", 1), (16, 16, 3, 1, 1, "none", 1)],
    # gradual downsampling, three stride-2 stages (more MACs, smaller receptive-field jumps)
    "s222": [(3, 16, 5, 2, 2, "relu", 1), (16, 24, 3, 2, 1, "relu", 1), (24, 32, 3, 2, 1, "relu", 1),
             (32, 16, 1, 1, 0, "none", 1)],
    # depthwise-separable version of s222 (cheaper MACs, more layers)
    "s222_dw": [(3, 16, 5, 2, 2, "relu", 1), (16, 16, 3, 2, 1, "relu", 16), (16, 32, 1, 1, 0, "relu", 1),
                (32, 32, 3, 2, 1, "relu", 32), (32, 48, 1, 1, 0, "relu", 1), (48, 16, 1, 1, 0, "none", 1)],
    # many small channels at 1/16 (32 channels, each 4x smaller than a 1/8 channel)
    "mcu_s16_n48": [(3, 16, 7, 2, 3, "relu", 1), (16, 16, 5, 4, 1, "relu", 1), (16, 48, 3, 2, 1, "none", 1)],
    # Task 5 "different encoder idea": GDN nonlinearity (Balle et al. 2017) instead of ReLU
    "mcu_gdn": [(3, 16, 7, 2, 3, "gdn", 1), (16, 16, 5, 4, 1, "gdn", 1), (16, 12, 3, 1, 1, "none", 1)],
}


def enc_stride(spec) -> int:
    s = 1
    for l in spec:
        s *= l[3]
    return s


def enc_channels(spec) -> int:
    return spec[-1][1]


class GDN(nn.Module):
    """Generalised divisive normalisation: y_i = x_i / sqrt(beta_i + sum_j gamma_ij x_j^2)."""

    def __init__(self, ch: int):
        super().__init__()
        self.beta = nn.Parameter(torch.ones(ch))
        self.gamma = nn.Parameter(0.1 * torch.eye(ch))

    def forward(self, x):
        beta = self.beta.abs() + 1e-6
        gamma = self.gamma.abs()
        norm = F.conv2d(x * x, gamma.view(*gamma.shape, 1, 1), beta)
        return x * torch.rsqrt(norm)


def fake_quant_w(w):
    s = w.detach().abs().flatten(1).amax(1).clamp_min(1e-8) / 127.0
    s = s.view(-1, *([1] * (w.dim() - 1)))
    q = torch.clamp(torch.round(w / s), -127, 127) * s
    return w + (q - w).detach()


class ActFQ(nn.Module):
    """per-tensor asymmetric int8 fake quant with EMA range (enabled for QAT only)."""

    def __init__(self, relu):
        super().__init__()
        self.relu = relu
        self.register_buffer("lo", torch.tensor(0.0)); self.register_buffer("hi", torch.tensor(1.0))
        self.register_buffer("init", torch.tensor(0))
        self.enabled = False

    def forward(self, x):
        if not self.enabled:
            return x
        if self.training:
            lo = torch.zeros((), device=x.device) if self.relu else x.detach().amin()
            hi = x.detach().amax()
            if int(self.init) == 0:
                self.lo.copy_(lo); self.hi.copy_(hi); self.init.fill_(1)
            else:
                self.lo.mul_(0.99).add_(0.01 * lo); self.hi.mul_(0.99).add_(0.01 * hi)
        s = (self.hi - self.lo).clamp_min(1e-6) / 255.0
        zp = torch.round(-128 - self.lo / s)
        q = (torch.clamp(torch.round(x / s) + zp, -128, 127) - zp) * s
        return x + (q - x).detach()


class Encoder(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = [tuple(l) for l in spec]
        self.convs = nn.ModuleList()
        self.acts = nn.ModuleList()
        self.aq = nn.ModuleList([ActFQ(relu=False)])
        for cin, cout, k, s, p, act, g in self.spec:
            self.convs.append(nn.Conv2d(cin, cout, k, s, p, groups=g))
            self.acts.append(GDN(cout) if act == "gdn" else (nn.ReLU() if act == "relu" else nn.Identity()))
            self.aq.append(ActFQ(relu=(act == "relu")))
        self.qat = False

    def set_qat(self, on):
        self.qat = on
        for a in self.aq:
            a.enabled = on

    def forward(self, x):
        # input pixels in [0,1]; the device feeds (pixel8 - 128) with scale 1/255
        x = self.aq[0](x)
        for i, (c, a) in enumerate(zip(self.convs, self.acts)):
            w = fake_quant_w(c.weight) if self.qat else c.weight
            x = a(F.conv2d(x, w, c.bias, c.stride, c.padding, groups=c.groups))
            x = self.aq[i + 1](x)
        return x

    def macs(self, H=144, W=176) -> int:
        tot = 0
        for cin, cout, k, s, p, act, g in self.spec:
            H = (H + 2 * p - k) // s + 1; W = (W + 2 * p - k) // s + 1
            tot += H * W * cout * (cin // g) * k * k
            if act == "gdn":
                tot += H * W * cout * cout
        return tot

    def params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ----------------------------------------------------------------------------
# latent quantisation + tail drop
# ----------------------------------------------------------------------------
def quantize_latent(z, bits: int):
    """sigmoid squash to (0,1), then round to 2^bits-1 levels (straight-through rounding).

    A straight-through *clamp* made every latent saturate outside [0,1] within a few
    hundred steps (each channel collapsed to 1 bit, ~12 dB). The sigmoid keeps a true
    gradient everywhere. On the device the sigmoid+rounding is a 256-entry lookup table
    from the int8 output code (export_b2.py builds it), so it costs nothing at run time."""
    L = (1 << bits) - 1
    zs = torch.sigmoid(z)
    q = torch.round(zs * L) / L
    return zs + (q - zs).detach()


def tail_drop(z, k):
    """keep the first k channels. k: int or LongTensor [B]."""
    B, N = z.shape[:2]
    if isinstance(k, int):
        if k >= N:
            return z
        m = torch.zeros(1, N, 1, 1, device=z.device); m[:, :k] = 1
        return z * m
    idx = torch.arange(N, device=z.device).view(1, N)
    m = (idx < k.view(B, 1)).float().view(B, N, 1, 1)
    return z * m


# ----------------------------------------------------------------------------
# decoders
# ----------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, 1, 1); self.c2 = nn.Conv2d(c, c, 3, 1, 1)

    def forward(self, x):
        return x + self.c2(F.leaky_relu(self.c1(F.leaky_relu(x, 0.2)), 0.2))


class CNNDecoder(nn.Module):
    """Same family for D1..D4: width w at latent resolution, halving after each x2 upsample
    (sub-pixel conv), `nb` residual blocks per stage."""

    def __init__(self, N: int, w: int, nb: int, stride: int = 8):
        super().__init__()
        ups = int(round(math.log2(stride)))
        layers = [nn.Conv2d(N, w, 3, 1, 1)]
        c = w
        for u in range(ups):
            layers += [ResBlock(c) for _ in range(nb)]
            co = max(c // 2, 16)
            layers += [nn.Conv2d(c, co * 4, 3, 1, 1), nn.PixelShuffle(2), nn.LeakyReLU(0.2)]
            c = co
        layers += [ResBlock(c) for _ in range(max(1, nb // 2))]
        layers += [nn.Conv2d(c, 3, 3, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return torch.sigmoid(self.net(z))


DECODERS = {  # name -> (width, blocks per stage)
    "D1": (32, 1), "D2": (64, 2), "D3": (128, 3), "D4": (192, 4),
}


class WindowAttention(nn.Module):
    def __init__(self, dim, heads, ws):
        super().__init__()
        self.h, self.ws = heads, ws
        self.qkv = nn.Linear(dim, dim * 3); self.proj = nn.Linear(dim, dim)
        self.rel = nn.Parameter(torch.zeros(heads, (2 * ws - 1) ** 2))
        coords = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing="ij")).flatten(1)
        rel = coords[:, :, None] - coords[:, None, :]
        rel = (rel[0] + ws - 1) * (2 * ws - 1) + (rel[1] + ws - 1)
        self.register_buffer("rel_idx", rel, persistent=False)

    def forward(self, x):  # x: [B*nW, ws*ws, C]
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        bias = self.rel[:, self.rel_idx].unsqueeze(0)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(C // self.h) + bias
        x = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(x)


class SwinBlock(nn.Module):
    def __init__(self, dim, heads, ws, shift):
        super().__init__()
        self.ws, self.shift = ws, shift
        self.n1 = nn.LayerNorm(dim); self.att = WindowAttention(dim, heads, ws)
        self.n2 = nn.LayerNorm(dim); self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):  # [B,H,W,C], H,W multiples of ws
        B, H, W, C = x.shape
        y = self.n1(x)
        if self.shift:
            y = torch.roll(y, (-self.ws // 2, -self.ws // 2), (1, 2))
        ws = self.ws
        y = y.view(B, H // ws, ws, W // ws, ws, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, C)
        y = self.att(y).view(B, H // ws, W // ws, ws, ws, C).permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, C)
        if self.shift:
            y = torch.roll(y, (self.ws // 2, self.ws // 2), (1, 2))
        x = x + y
        return x + self.mlp(self.n2(x))


class TransformerDecoder(nn.Module):
    """Alternative architecture: shifted-window transformer at latent resolution, then a
    light sub-pixel upsampler. Much larger than anything that could run on the Nano."""

    def __init__(self, N: int, dim: int = 192, depth: int = 8, heads: int = 6, ws: int = 8, stride: int = 8):
        super().__init__()
        self.ws = ws
        self.embed = nn.Conv2d(N, dim, 3, 1, 1)
        self.blocks = nn.ModuleList([SwinBlock(dim, heads, ws, shift=(i % 2 == 1)) for i in range(depth)])
        self.up = CNNDecoder(dim, 96, 1, stride)
        self.up.net[0] = nn.Conv2d(dim, 96, 3, 1, 1)

    def forward(self, z):
        B, N, h, w = z.shape
        ph, pw = (-h) % self.ws, (-w) % self.ws
        x = F.pad(self.embed(z), (0, pw, 0, ph), mode="replicate").permute(0, 2, 3, 1)
        for b in self.blocks:
            x = b(x)
        x = x.permute(0, 3, 1, 2)[:, :, :h, :w]
        return self.up(x)


def make_decoder(name: str, N: int, stride: int) -> nn.Module:
    if name in DECODERS:
        w, nb = DECODERS[name]
        return CNNDecoder(N, w, nb, stride)
    if name == "swin":
        return TransformerDecoder(N, stride=stride)
    raise ValueError(name)


class Codec(nn.Module):
    def __init__(self, enc: str = "mcucoder", dec: str = "D2", bits: int = 5):
        super().__init__()
        self.enc_name, self.dec_name, self.bits = enc, dec, bits
        self.encoder = Encoder(ENCODERS[enc])
        self.N = enc_channels(ENCODERS[enc])
        self.stride = enc_stride(ENCODERS[enc])
        self.decoder = make_decoder(dec, self.N, self.stride)

    def latent(self, x):
        return quantize_latent(self.encoder(x), self.bits)

    def forward(self, x, k=None):
        z = self.latent(x)
        if k is None and self.training:
            k = torch.randint(1, self.N + 1, (x.shape[0],), device=x.device)
        if k is not None:
            z = tail_drop(z, k)
        return self.decoder(z)


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
class CropDataset(torch.utils.data.Dataset):
    """Random crops from a folder of large images (DIV2K), images cached in RAM as uint8."""

    def __init__(self, files, crop=128, per_image=64, max_side=1024):
        from PIL import Image
        self.crop, self.per = crop, per_image
        self.imgs = []
        for f in files:
            im = Image.open(f).convert("RGB")
            s = max_side / max(im.size)
            if s < 1:
                im = im.resize((int(im.width * s), int(im.height * s)), Image.BICUBIC)
            self.imgs.append(np.asarray(im))

    def __len__(self):
        return len(self.imgs) * self.per

    def __getitem__(self, i):
        im = self.imgs[i % len(self.imgs)]
        H, W, _ = im.shape
        y = random.randint(0, H - self.crop); x = random.randint(0, W - self.crop)
        p = im[y:y + self.crop, x:x + self.crop]
        if random.random() < 0.5:
            p = p[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(p)).permute(2, 0, 1).float() / 255.0


def load_kodak(folder):
    from PIL import Image
    fs = sorted(f for f in os.listdir(folder) if f.lower().endswith(".png"))
    return [torch.from_numpy(np.asarray(Image.open(os.path.join(folder, f)).convert("RGB"))).permute(2, 0, 1).float() / 255.0
            for f in fs], fs


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
class Metrics:
    def __init__(self, device):
        self.device = device
        self.lp = None
        try:
            import lpips
            self.lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        except Exception as e:  # pragma: no cover
            print("LPIPS unavailable:", e)
        try:
            from pytorch_msssim import ms_ssim
            self.ms = ms_ssim
        except Exception:
            self.ms = None

    @torch.no_grad()
    def __call__(self, rec, ref) -> dict:
        rec = rec.clamp(0, 1)
        mse = F.mse_loss(rec, ref).item()
        out = dict(mse=mse * 255.0 ** 2, psnr=10 * math.log10(1.0 / max(mse, 1e-12)))
        if self.ms is not None:
            out["ms_ssim"] = float(self.ms(rec, ref, data_range=1.0, size_average=True))
        if self.lp is not None:
            out["lpips"] = float(self.lp(rec * 2 - 1, ref * 2 - 1).mean())
        return out


def pad_to(x, m):
    H, W = x.shape[-2:]
    ph, pw = (-H) % m, (-W) % m
    return F.pad(x, (0, pw, 0, ph), mode="replicate"), H, W


@torch.no_grad()
def eval_codec(model: Codec, kodak, metrics: Metrics, ks=None, device="cpu", z_override=None) -> list[dict]:
    """Quality metrics over Kodak for every prefix length k. payload bpp excludes headers."""
    model.eval()
    ks = ks or list(range(1, model.N + 1))
    rows = {k: [] for k in ks}
    for i, img in enumerate(kodak):
        x = img.unsqueeze(0).to(device)
        xp, H, W = pad_to(x, model.stride)
        z = model.latent(xp) if z_override is None else z_override[i].to(device)
        h, w = z.shape[-2:]
        for k in ks:
            rec = model.decoder(tail_drop(z, k))[..., :H, :W]
            m = metrics(rec, x)
            m["bpp"] = k * model.bits * h * w / (H * W)
            m["bytes"] = math.ceil(k * model.bits * h * w / 8)
            rows[k].append(m)
    out = []
    for k in ks:
        agg = {key: float(np.mean([r[key] for r in rows[k]])) for key in rows[k][0]}
        agg["k"] = k
        out.append(agg)
    return out


def jpeg_curve(kodak, metrics: Metrics, qualities=(5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 95), device="cpu"):
    from PIL import Image
    out = []
    for q in qualities:
        rows = []
        for img in kodak:
            arr = (img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            buf = io.BytesIO(); Image.fromarray(arr).save(buf, format="JPEG", quality=q)
            n = buf.tell(); buf.seek(0)
            rec = torch.from_numpy(np.asarray(Image.open(buf).convert("RGB"))).permute(2, 0, 1).float().unsqueeze(0) / 255
            m = metrics(rec.to(device), img.unsqueeze(0).to(device))
            m["bpp"] = n * 8 / (arr.shape[0] * arr.shape[1]); m["bytes"] = n
            rows.append(m)
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        agg["quality"] = q
        out.append(agg)
    return out


def streaming_sram(spec, W=176) -> dict:
    """SRAM of the firmware's row-streamed encoder: each layer keeps a ring of k rows
    of its input (int8, HWC). The camera frame buffer is counted separately."""
    rings, Wc = [], W
    for cin, cout, k, s, p, act, g in spec:
        rings.append(k * Wc * cin)
        Wc = (Wc + 2 * p - k) // s + 1
    return dict(ring_bytes=int(sum(rings)), rings=rings, latent_w=Wc)

# ---- b2_train.py ----
"""B2 training / evaluation driver (runs on a Kaggle GPU, or locally for smoke tests).

stage1: baseline + encoder exploration (incl. the GDN "different idea"), JPEG curve
stage2: CNN decoder-capacity ablation D1..D4 (encoder arch, latent shape, payload fixed,
        encoder trained jointly with each), final configuration, alternative
        (transformer) decoder on the frozen final latent, QAT of the final model.

    python b2_train.py --stage 1 --train-dir <DIV2K> --kodak <kodak dir> --out out --steps-explore 15000
    python b2_train.py --stage 2 --enc mcucoder --final-dec D3 ...
"""

import argparse
import copy
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F


DEV = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def loader(files, crop, batch, workers):
    ds = CropDataset(files, crop=crop)
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers,
                                       drop_last=True, persistent_workers=workers > 0)


def infinite(dl):
    while True:
        for b in dl:
            yield b


def train(model: Codec, dl, steps: int, lr: float, params=None, log=print, tag=""):
    model.to(DEV).train()
    params = list(params if params is not None else model.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=min(0.3, max(0.05, 3.0 / steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    it = infinite(dl)
    t0, run = time.time(), None
    # divergence guard (stage-2 v1 lost D4 and the 60k-step final run to fp16 overflow -> NaN weights):
    # skip non-finite steps; snapshot every SNAP steps; on NaN weights or a streak of bad steps roll back
    # to the snapshot and halve the learning rate for the rest of the run.
    SNAP, MAX_BAD = 500, 25
    snap = (copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()))
    lr_mult, bad, n_skip, n_roll = 1.0, 0, 0, 0
    for step in range(1, steps + 1):
        x = next(it).to(DEV, non_blocking=True)
        z = quantize_latent(model.encoder(x), model.bits)              # encoder in fp32
        k = torch.randint(1, model.N + 1, (x.shape[0],), device=DEV)   # tail drop
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            rec = model.decoder(tail_drop(z, k))
        loss = F.mse_loss(rec.float(), x)
        opt.zero_grad(set_to_none=True)
        lv = loss.item()
        if np.isfinite(lv):
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
            bad = 0
            run = lv if run is None else 0.98 * run + 0.02 * lv
        else:
            bad += 1; n_skip += 1
        sched.step()
        if lr_mult != 1.0:
            for g in opt.param_groups:
                g["lr"] *= lr_mult
        if bad >= MAX_BAD or (step % SNAP == 0 and not all(torch.isfinite(p).all() for p in params)):
            model.load_state_dict(snap[0]); opt.load_state_dict(snap[1])
            lr_mult *= 0.5; bad = 0; n_roll += 1
            log(f"  [{tag}] step {step}: diverged -> rolled back to last snapshot, lr x{lr_mult:g}")
        elif step % SNAP == 0:
            snap = (copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()))
        if step % 500 == 0 or step == steps:
            psnr = 10 * np.log10(1 / max(run or 1.0, 1e-10))
            log(f"  [{tag}] step {step}/{steps} loss {run or float('nan'):.5f} (~{psnr:.2f} dB, all-k mix) "
                f"{step / (time.time() - t0):.1f} it/s skipped {n_skip} rollbacks {n_roll}")
    if not all(torch.isfinite(p).all() for p in params):
        model.load_state_dict(snap[0]); log(f"  [{tag}] end: non-finite weights -> last snapshot")
    model.eval()
    return model


def device_cost(enc: str) -> dict:
    m = Codec(enc, "D1")
    spec = ENCODERS[enc]
    return dict(enc_params=m.encoder.params(), enc_macs_qcif=m.encoder.macs(144, 176),
                flash_int8_bytes=int(sum(c.weight.numel() for c in m.encoder.convs) + 4 * sum(c.out_channels for c in m.encoder.convs) * 3),
                stream_sram=streaming_sram(spec)["ring_bytes"], N=m.N, stride=enc_stride(spec),
                deployable=not any(l[5] == "gdn" for l in spec))


def save(model, out, name, extra=None):
    d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), enc=model.enc_name, dec=model.dec_name, bits=model.bits), os.path.join(d, "model.pt"))
    if extra is not None:
        with open(os.path.join(d, "metrics.json"), "w") as f:
            json.dump(extra, f, indent=1)


def summary_row(res):
    by_k = {r["k"]: r for r in res}
    N = max(by_k)
    pick = lambda k: by_k[min(k, N)]
    return {f"psnr_k{k}": round(pick(k)["psnr"], 3) for k in (1, 3, 6, 12, N)} | \
           {"bpp_full": round(by_k[N]["bpp"], 4), "lpips_full": round(by_k[N].get("lpips", -1), 4),
            "ms_ssim_full": round(by_k[N].get("ms_ssim", -1), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--kodak", required=True)
    ap.add_argument("--out", default="b2_out")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bits", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--steps-explore", type=int, default=15000)
    ap.add_argument("--steps-dec", type=int, default=20000)
    ap.add_argument("--steps-final", type=int, default=60000)
    ap.add_argument("--steps-alt", type=int, default=30000)
    ap.add_argument("--steps-qat", type=int, default=8000)
    ap.add_argument("--encoders", default="mcucoder,mcu_n16,s222,s222_dw,mcu_s16_n48,mcu_gdn")
    ap.add_argument("--enc", default="mcucoder", help="stage 2: chosen encoder")
    ap.add_argument("--final-dec", default="D3")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--only", default="", help="stage 2 parts: dec,final,alt,qat")
    a = ap.parse_args()
    set_seed(0)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, f"log_stage{a.stage}.txt"), "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    files = sorted(glob.glob(os.path.join(a.train_dir, "**", "*.png"), recursive=True))
    files = [f for f in files if "kodim" not in os.path.basename(f)]
    if a.max_images:
        files = files[:a.max_images]
    log(f"device {DEV}; {len(files)} training images; stage {a.stage}")
    dl = loader(files, a.crop, a.batch, a.workers)
    kodak, names = load_kodak(a.kodak)
    metrics = Metrics(DEV)
    res_path = os.path.join(a.out, f"results_stage{a.stage}.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}

    def dump():
        with open(res_path, "w") as f:
            json.dump(results, f, indent=1)

    if a.stage == 1:
        if "jpeg" not in results:
            results["jpeg"] = jpeg_curve(kodak, metrics, device=DEV); dump()
            log("jpeg done")
        for enc in a.encoders.split(","):
            name = f"explore_{enc}_D2"
            if name in results:
                continue
            set_seed(0)
            m = Codec(enc, "D2", a.bits)
            train(m, dl, a.steps_explore, a.lr, log=log, tag=name)
            r = eval_codec(m, kodak, metrics, device=DEV)
            results[name] = dict(enc=enc, dec="D2", bits=a.bits, steps=a.steps_explore, device=device_cost(enc),
                                 kodak=r, summary=summary_row(r))
            save(m, a.out, name, results[name]); dump()
            log(f"{name}: {results[name]['summary']}")

    if a.stage == 2:
        parts = a.only.split(",") if a.only else ["dec", "final", "alt", "qat"]
        if "dec" in parts:
            for dec in ("D1", "D2", "D3", "D4"):
                name = f"decab_{a.enc}_{dec}"
                if name in results:
                    continue
                set_seed(0)
                m = Codec(a.enc, dec, a.bits)
                train(m, dl, a.steps_dec, a.lr, log=log, tag=name)
                r = eval_codec(m, kodak, metrics, device=DEV)
                results[name] = dict(enc=a.enc, dec=dec, bits=a.bits, steps=a.steps_dec,
                                     dec_params=sum(p.numel() for p in m.decoder.parameters()),
                                     kodak=r, summary=summary_row(r))
                save(m, a.out, name, results[name]); dump()
                log(f"{name}: {results[name]['summary']}")
        final_name = f"final_{a.enc}_{a.final_dec}"
        if "final" in parts and final_name not in results:
            set_seed(1)
            m = Codec(a.enc, a.final_dec, a.bits)
            train(m, dl, a.steps_final, a.lr, log=log, tag=final_name)
            r = eval_codec(m, kodak, metrics, device=DEV)
            results[final_name] = dict(enc=a.enc, dec=a.final_dec, bits=a.bits, steps=a.steps_final,
                                       dec_params=sum(p.numel() for p in m.decoder.parameters()),
                                       kodak=r, summary=summary_row(r))
            save(m, a.out, final_name, results[final_name]); dump()
            log(f"{final_name}: {results[final_name]['summary']}")
        if ("alt" in parts or "qat" in parts) and final_name in results:
            base = Codec(a.enc, a.final_dec, a.bits)
            base.load_state_dict(torch.load(os.path.join(a.out, final_name, "model.pt"), map_location="cpu")["state_dict"])
            base.to(DEV)
        alt_name = f"alt_{a.enc}_swin"
        if "alt" in parts and alt_name not in results and final_name in results:
            set_seed(2)
            m = Codec(a.enc, "swin", a.bits)
            m.encoder.load_state_dict(base.encoder.state_dict())
            for p in m.encoder.parameters():
                p.requires_grad_(False)
            train(m, dl, a.steps_alt, a.lr / 2, params=m.decoder.parameters(), log=log, tag=alt_name)
            r = eval_codec(m, kodak, metrics, device=DEV)
            results[alt_name] = dict(enc=a.enc, dec="swin", bits=a.bits, steps=a.steps_alt, encoder_frozen_from=final_name,
                                     dec_params=sum(p.numel() for p in m.decoder.parameters()),
                                     kodak=r, summary=summary_row(r))
            save(m, a.out, alt_name, results[alt_name]); dump()
            log(f"{alt_name}: {results[alt_name]['summary']}")
        if "qat" in parts and final_name in results:
            # (1) immediately before QAT = int8 PTQ simulation of the final model
            for bits in (a.bits, 4, 6):
                name = f"qat_{a.enc}_{a.final_dec}_b{bits}"
                if name in results:
                    continue
                m = copy.deepcopy(base)
                m.bits = bits
                # calibrate fake-quant ranges on training crops (no Kodak)
                m.encoder.set_qat(True); m.train()
                with torch.no_grad():
                    it = iter(dl)
                    for _ in range(50):
                        m.encoder(next(it).to(DEV))
                m.eval()
                before = eval_codec(m, kodak, metrics, device=DEV)
                set_seed(3)
                train(m, dl, a.steps_qat, a.lr / 5, log=log, tag=name)
                after = eval_codec(m, kodak, metrics, device=DEV)
                ranges = [(float(q.lo), float(q.hi)) for q in m.encoder.aq]
                results[name] = dict(enc=a.enc, dec=a.final_dec, bits=bits, steps=a.steps_qat,
                                     before_ptq=before, after_qat=after, act_ranges=ranges,
                                     summary_before=summary_row(before), summary_after=summary_row(after))
                save(m, a.out, name, results[name]); dump()
                log(f"{name}: before {results[name]['summary_before']} after {results[name]['summary_after']}")
    log("done")



os.makedirs('/kaggle/working/b2_out', exist_ok=True)
open('/kaggle/working/b2_out/results_stage2.json', 'w').write('{\n "decab_s222_D1": {\n  "enc": "s222",\n  "dec": "D1",\n  "bits": 5,\n  "steps": 20000,\n  "dec_params": 74547,\n  "kodak": [\n   {\n    "mse": 692.9102870533825,\n    "psnr": 20.167864282069107,\n    "ms_ssim": 0.783733973900477,\n    "lpips": 0.7423116154968739,\n    "bpp": 0.078125,\n    "bytes": 3840.0,\n    "k": 1\n   },\n   {\n    "mse": 356.1214849127282,\n    "psnr": 23.061317346611077,\n    "ms_ssim": 0.8456437190373739,\n    "lpips": 0.6241468091805776,\n    "bpp": 0.15625,\n    "bytes": 7680.0,\n    "k": 2\n   },\n   {\n    "mse": 314.70401054175454,\n    "psnr": 23.600363587912636,\n    "ms_ssim": 0.8707107156515121,\n    "lpips": 0.5829327814280987,\n    "bpp": 0.234375,\n    "bytes": 11520.0,\n    "k": 3\n   },\n   {\n    "mse": 288.117704454271,\n    "psnr": 23.999306639172023,\n    "ms_ssim": 0.8844822297493616,\n    "lpips": 0.5504481631020705,\n    "bpp": 0.3125,\n    "bytes": 15360.0,\n    "k": 4\n   },\n   {\n    "mse": 277.7221590407862,\n    "psnr": 24.1564217531988,\n    "ms_ssim": 0.8909636264046034,\n    "lpips": 0.5354673018058141,\n    "bpp": 0.390625,\n    "bytes": 19200.0,\n    "k": 5\n   },\n   {\n    "mse": 275.36073654773645,\n    "psnr": 24.19736434551245,\n    "ms_ssim": 0.8941743224859238,\n    "lpips": 0.5317555678387483,\n    "bpp": 0.46875,\n    "bytes": 23040.0,\n    "k": 6\n   },\n   {\n    "mse": 274.6646883944777,\n    "psnr": 24.209244277247063,\n    "ms_ssim": 0.8947495321432749,\n    "lpips": 0.5316226705908775,\n    "bpp": 0.546875,\n    "bytes": 26880.0,\n    "k": 7\n   },\n   {\n    "mse": 273.9042607114243,\n    "psnr": 24.223192189905188,\n    "ms_ssim": 0.8953056956330935,\n    "lpips": 0.5316876967748007,\n    "bpp": 0.625,\n    "bytes": 30720.0,\n    "k": 8\n   },\n   {\n    "mse": 273.68862877629,\n    "psnr": 24.22688418195867,\n    "ms_ssim": 0.8953910544514656,\n    "lpips": 0.5308586036165556,\n    "bpp": 0.703125,\n    "bytes": 34560.0,\n    "k": 9\n   },\n   {\n    "mse": 273.6749562638579,\n    "psnr": 24.227133124794054,\n    "ms_ssim": 0.8953877389431,\n    "lpips": 0.5308727410932382,\n    "bpp": 0.78125,\n    "bytes": 38400.0,\n    "k": 10\n   },\n   {\n    "mse": 273.70661676613963,\n    "psnr": 24.226626487633997,\n    "ms_ssim": 0.8954150180021921,\n    "lpips": 0.5308565720915794,\n    "bpp": 0.859375,\n    "bytes": 42240.0,\n    "k": 11\n   },\n   {\n    "mse": 273.69212828089076,\n    "psnr": 24.22697782835468,\n    "ms_ssim": 0.8954538678129514,\n    "lpips": 0.5307177056868871,\n    "bpp": 0.9375,\n    "bytes": 46080.0,\n    "k": 12\n   },\n   {\n    "mse": 273.6714949242014,\n    "psnr": 24.227328868593116,\n    "ms_ssim": 0.895465761423111,\n    "lpips": 0.5307003408670425,\n    "bpp": 1.015625,\n    "bytes": 49920.0,\n    "k": 13\n   },\n   {\n    "mse": 273.67078051429417,\n    "psnr": 24.227338321543332,\n    "ms_ssim": 0.8954658334453901,\n    "lpips": 0.530703225483497,\n    "bpp": 1.09375,\n    "bytes": 53760.0,\n    "k": 14\n   },\n   {\n    "mse": 273.670062004021,\n    "psnr": 24.22735286088692,\n    "ms_ssim": 0.8954663599530855,\n    "lpips": 0.5306979690988859,\n    "bpp": 1.171875,\n    "bytes": 57600.0,\n    "k": 15\n   },\n   {\n    "mse": 273.67003897888935,\n    "psnr": 24.227351501116548,\n    "ms_ssim": 0.8954663972059885,\n    "lpips": 0.5307011703650156,\n    "bpp": 1.25,\n    "bytes": 61440.0,\n    "k": 16\n   }\n  ],\n  "summary": {\n   "psnr_k1": 20.168,\n   "psnr_k3": 23.6,\n   "psnr_k6": 24.197,\n   "psnr_k12": 24.227,\n   "psnr_k16": 24.227,\n   "bpp_full": 1.25,\n   "lpips_full": 0.5307,\n   "ms_ssim_full": 0.8955\n  }\n },\n "decab_s222_D2": {\n  "enc": "s222",\n  "dec": "D2",\n  "bits": 5,\n  "steps": 20000,\n  "dec_params": 309971,\n  "kodak": [\n   {\n    "mse": 681.1679657315835,\n    "psnr": 20.250927508969315,\n    "ms_ssim": 0.7875479732950529,\n    "lpips": 0.7356241444746653,\n    "bpp": 0.078125,\n    "bytes": 3840.0,\n    "k": 1\n   },\n   {\n    "mse": 345.1989440705802,\n    "psnr": 23.214323416402156,\n    "ms_ssim": 0.8505992641051611,\n    "lpips": 0.6175913761059443,\n    "bpp": 0.15625,\n    "bytes": 7680.0,\n    "k": 2\n   },\n   {\n    "mse": 264.1931335518166,\n    "psnr": 24.603351923722098,\n    "ms_ssim": 0.8763815139730772,\n    "lpips": 0.5509639655550321,\n    "bpp": 0.234375,\n    "bytes": 11520.0,\n    "k": 3\n   },\n   {\n    "mse": 234.73272833580268,\n    "psnr": 25.155163544290215,\n    "ms_ssim": 0.8951802750428518,\n    "lpips": 0.5063889274994532,\n    "bpp": 0.3125,\n    "bytes": 15360.0,\n    "k": 4\n   },\n   {\n    "mse": 215.52285373072664,\n    "psnr": 25.534319780433947,\n    "ms_ssim": 0.9081976587573687,\n    "lpips": 0.4829822356502215,\n    "bpp": 0.390625,\n    "bytes": 19200.0,\n    "k": 5\n   },\n   {\n    "mse": 211.16284917807207,\n    "psnr": 25.64037752314481,\n    "ms_ssim": 0.9120647236704826,\n    "lpips": 0.47278785953919095,\n    "bpp": 0.46875,\n    "bytes": 23040.0,\n    "k": 6\n   },\n   {\n    "mse": 210.64792018005392,\n    "psnr": 25.65101467058625,\n    "ms_ssim": 0.9127561623851458,\n    "lpips": 0.4710675763587157,\n    "bpp": 0.546875,\n    "bytes": 26880.0,\n    "k": 7\n   },\n   {\n    "mse": 210.2068482345203,\n    "psnr": 25.663525930754812,\n    "ms_ssim": 0.9132747650146484,\n    "lpips": 0.4706692037483056,\n    "bpp": 0.625,\n    "bytes": 30720.0,\n    "k": 8\n   },\n   {\n    "mse": 209.95607868680963,\n    "psnr": 25.67005639894859,\n    "ms_ssim": 0.9134504695733389,\n    "lpips": 0.47032567237814266,\n    "bpp": 0.703125,\n    "bytes": 34560.0,\n    "k": 9\n   },\n   {\n    "mse": 209.97191587703128,\n    "psnr": 25.67018265526599,\n    "ms_ssim": 0.913440021375815,\n    "lpips": 0.47019755591948825,\n    "bpp": 0.78125,\n    "bytes": 38400.0,\n    "k": 10\n   },\n   {\n    "mse": 209.9282807292184,\n    "psnr": 25.67116483198936,\n    "ms_ssim": 0.9135002046823502,\n    "lpips": 0.4700779505074024,\n    "bpp": 0.859375,\n    "bytes": 42240.0,\n    "k": 11\n   },\n   {\n    "mse": 209.92862074417644,\n    "psnr": 25.671164977786475,\n    "ms_ssim": 0.913500559826692,\n    "lpips": 0.4700806885957718,\n    "bpp": 0.9375,\n    "bytes": 46080.0,\n    "k": 12\n   },\n   {\n    "mse": 209.92753036225622,\n    "psnr": 25.671205097122705,\n    "ms_ssim": 0.9135007758935293,\n    "lpips": 0.47008541350563365,\n    "bpp": 1.015625,\n    "bytes": 49920.0,\n    "k": 13\n   },\n   {\n    "mse": 209.92715407483047,\n    "psnr": 25.671213104576584,\n    "ms_ssim": 0.91350074360768,\n    "lpips": 0.4700801136593024,\n    "bpp": 1.09375,\n    "bytes": 53760.0,\n    "k": 14\n   },\n   {\n    "mse": 209.92750670629903,\n    "psnr": 25.67120079421211,\n    "ms_ssim": 0.9135007684429487,\n    "lpips": 0.47007868190606433,\n    "bpp": 1.171875,\n    "bytes": 57600.0,\n    "k": 15\n   },\n   {\n    "mse": 209.92695694185386,\n    "psnr": 25.671218681620967,\n    "ms_ssim": 0.9135007585088412,\n    "lpips": 0.47007904822627705,\n    "bpp": 1.25,\n    "bytes": 61440.0,\n    "k": 16\n   }\n  ],\n  "summary": {\n   "psnr_k1": 20.251,\n   "psnr_k3": 24.603,\n   "psnr_k6": 25.64,\n   "psnr_k12": 25.671,\n   "psnr_k16": 25.671,\n   "bpp_full": 1.25,\n   "lpips_full": 0.4701,\n   "ms_ssim_full": 0.9135\n  }\n },\n "decab_s222_D3": {\n  "enc": "s222",\n  "dec": "D3",\n  "bits": 5,\n  "steps": 20000,\n  "dec_params": 1573715,\n  "kodak": [\n   {\n    "mse": 675.6952647519938,\n    "psnr": 20.34287178515196,\n    "ms_ssim": 0.7898359522223473,\n    "lpips": 0.7123276107013226,\n    "bpp": 0.078125,\n    "bytes": 3840.0,\n    "k": 1\n   },\n   {\n    "mse": 332.3137933635735,\n    "psnr": 23.387996153847343,\n    "ms_ssim": 0.858168808122476,\n    "lpips": 0.5842932102580866,\n    "bpp": 0.15625,\n    "bytes": 7680.0,\n    "k": 2\n   },\n   {\n    "mse": 251.42509024153696,\n    "psnr": 24.85688264121688,\n    "ms_ssim": 0.8874177783727646,\n    "lpips": 0.4988103409608205,\n    "bpp": 0.234375,\n    "bytes": 11520.0,\n    "k": 3\n   },\n   {\n    "mse": 220.51729402301135,\n    "psnr": 25.435993924578458,\n    "ms_ssim": 0.9050422037641207,\n    "lpips": 0.4596320291360219,\n    "bpp": 0.3125,\n    "bytes": 15360.0,\n    "k": 4\n   },\n   {\n    "mse": 197.668539910228,\n    "psnr": 25.91936488485152,\n    "ms_ssim": 0.9163559824228287,\n    "lpips": 0.4356293889383475,\n    "bpp": 0.390625,\n    "bytes": 19200.0,\n    "k": 5\n   },\n   {\n    "mse": 180.71103383554146,\n    "psnr": 26.309629131378923,\n    "ms_ssim": 0.9255729789535204,\n    "lpips": 0.41351983572045964,\n    "bpp": 0.46875,\n    "bytes": 23040.0,\n    "k": 6\n   },\n   {\n    "mse": 169.55880595014605,\n    "psnr": 26.58806658250729,\n    "ms_ssim": 0.9326130300760269,\n    "lpips": 0.3983846673121055,\n    "bpp": 0.546875,\n    "bytes": 26880.0,\n    "k": 7\n   },\n   {\n    "mse": 169.3511624740495,\n    "psnr": 26.594361918456855,\n    "ms_ssim": 0.9329234510660172,\n    "lpips": 0.3978361766785383,\n    "bpp": 0.625,\n    "bytes": 30720.0,\n    "k": 8\n   },\n   {\n    "mse": 169.20358715069597,\n    "psnr": 26.599967733270205,\n    "ms_ssim": 0.9331377297639847,\n    "lpips": 0.39768161935110885,\n    "bpp": 0.703125,\n    "bytes": 34560.0,\n    "k": 9\n   },\n   {\n    "mse": 168.41655692442146,\n    "psnr": 26.6205782138645,\n    "ms_ssim": 0.9337682276964188,\n    "lpips": 0.39665914078553516,\n    "bpp": 0.78125,\n    "bytes": 38400.0,\n    "k": 10\n   },\n   {\n    "mse": 167.45199851720827,\n    "psnr": 26.646054339209968,\n    "ms_ssim": 0.9342881888151169,\n    "lpips": 0.3962935296197732,\n    "bpp": 0.859375,\n    "bytes": 42240.0,\n    "k": 11\n   },\n   {\n    "mse": 166.99989374865254,\n    "psnr": 26.658327150276534,\n    "ms_ssim": 0.9345375920335451,\n    "lpips": 0.39586788167556125,\n    "bpp": 0.9375,\n    "bytes": 46080.0,\n    "k": 12\n   },\n   {\n    "mse": 166.98170957206457,\n    "psnr": 26.659105452709497,\n    "ms_ssim": 0.934537465373675,\n    "lpips": 0.39583932670454186,\n    "bpp": 1.015625,\n    "bytes": 49920.0,\n    "k": 13\n   },\n   {\n    "mse": 166.98059805748926,\n    "psnr": 26.659153316028767,\n    "ms_ssim": 0.9345377410451571,\n    "lpips": 0.3958398085087538,\n    "bpp": 1.09375,\n    "bytes": 53760.0,\n    "k": 14\n   },\n   {\n    "mse": 166.98236279189587,\n    "psnr": 26.65908847042482,\n    "ms_ssim": 0.9345376988252004,\n    "lpips": 0.3958400208503008,\n    "bpp": 1.171875,\n    "bytes": 57600.0,\n    "k": 15\n   },\n   {\n    "mse": 166.9823514370364,\n    "psnr": 26.659088716391647,\n    "ms_ssim": 0.9345376988252004,\n    "lpips": 0.3958400779714187,\n    "bpp": 1.25,\n    "bytes": 61440.0,\n    "k": 16\n   }\n  ],\n  "summary": {\n   "psnr_k1": 20.343,\n   "psnr_k3": 24.857,\n   "psnr_k6": 26.31,\n   "psnr_k12": 26.658,\n   "psnr_k16": 26.659,\n   "bpp_full": 1.25,\n   "lpips_full": 0.3958,\n   "ms_ssim_full": 0.9345\n  }\n }\n}')

sys.argv = ["b2_train.py", "--stage", "2", "--train-dir", TRAIN_DIR, "--kodak", KODAK_DIR,
            "--out", "/kaggle/working/b2_out"] + ['--enc', 's222', '--final-dec', 'D3']
main()
