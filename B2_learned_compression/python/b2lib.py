"""B2 learned compression library (MCUCoder-style, progressive / ordered latent).

camera -> MCU encoder (int8) -> latent (N ordered channels, b-bit) -> BLE -> host decoder

Ordered channels come from tail-drop training: for every sample a prefix length k in
1..N is drawn and channels k..N-1 are zeroed, so z[:, :k] alone must reconstruct the
image and every extra channel refines it. Sending fewer channels = lower bitrate,
no re-encoding.

This file is self-contained (torch, torchvision, PIL, numpy; optional pytorch_msssim,
lpips) so it can be concatenated into a Kaggle kernel.
"""
from __future__ import annotations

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
    # ---- fast encoders (2026-12-13). On the Nano, s222 encodes in ~2.9 s and layers 0-1 (full / half
    # resolution, 13.1 of its 16.0 M MACs) take 2.6 s of that. Same latent (16 ch @1/8, 18x22 at QCIF),
    # so payload, BLE protocol and the decoders are unchanged; only the early, high-resolution layers shrink.
    # s222 with a thin 3x3 stem (8 ch): 7.0 M MACs
    "s222_lite": [(3, 8, 3, 2, 1, "relu", 1), (8, 24, 3, 2, 1, "relu", 1), (24, 32, 3, 2, 1, "relu", 1),
                  (32, 16, 1, 1, 0, "none", 1)],
    # patchify stem: non-overlapping 4x4 patches -> 16 ch at 1/4, then one 3x3/2: 3.6 M MACs
    "p4": [(3, 16, 4, 4, 0, "relu", 1), (16, 32, 3, 2, 1, "relu", 1), (32, 32, 1, 1, 0, "relu", 1),
           (32, 16, 1, 1, 0, "none", 1)],
    # extreme: non-overlapping 8x8 patches straight to 1/8, then two 1x1: 3.0 M MACs
    "p8": [(3, 32, 8, 8, 0, "relu", 1), (32, 32, 1, 1, 0, "relu", 1), (32, 16, 1, 1, 0, "none", 1)],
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
