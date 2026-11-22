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
    t0, run = time.time(), 0.0
    for step in range(1, steps + 1):
        x = next(it).to(DEV, non_blocking=True)
        z = quantize_latent(model.encoder(x), model.bits)              # encoder in fp32
        k = torch.randint(1, model.N + 1, (x.shape[0],), device=DEV)   # tail drop
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            rec = model.decoder(tail_drop(z, k))
        loss = F.mse_loss(rec.float(), x)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 500 == 0 or step == steps:
            psnr = 10 * np.log10(1 / max(run, 1e-10))
            log(f"  [{tag}] step {step}/{steps} loss {run:.5f} (~{psnr:.2f} dB, all-k mix) {step / (time.time() - t0):.1f} it/s")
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




sys.argv = ["b2_train.py", "--stage", "1", "--train-dir", TRAIN_DIR, "--kodak", KODAK_DIR,
            "--out", "/kaggle/working/b2_out"] + ['--steps-explore', '15000', '--workers', '4']
main()
