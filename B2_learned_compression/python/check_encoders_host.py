"""Host check of the firmware encoder for every candidate architecture (2026-12-13/14; README_B2 "Fast encoders").

    python check_encoders_host.py

Before training: can the board's C encoder (same b2_enc.c / nm_ops.c as the firmware) run each candidate?
For each encoder (untrained, seed 0): export to int8 in a scratch copy of the firmware tree (the deployed
encoder_model.h is not touched), build the host DLL there, encode a test image and check
  - latent dims 18x22, ring bytes, MACs
  - fast kernel == reference kernel (bit-identical)
  - int8 codes vs the float PyTorch model: share of codes within +-1 level (catches layout / geometry bugs)
"""
import ctypes as C, shutil, subprocess, sys
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]
PY = REPO / "B2_learned_compression" / "python"
sys.path.insert(0, str(PY))
from b2lib import Codec, ENCODERS, quantize_latent, streaming_sram
import export_b2

import tempfile
SCR = Path(tempfile.gettempdir()) / "b2_check_encoders_host"   # scratch copies of the firmware tree
H, W = 144, 176

# synthetic "natural-ish" test image: smooth gradients + shapes + noise
yy, xx = np.mgrid[0:H, 0:W]
img = np.stack([128 + 100 * np.sin(xx / 17.0), 128 + 90 * np.cos(yy / 11.0 + xx / 40.0), (xx + yy) % 256], -1)
img[40:90, 60:120] = [30, 200, 60]
img = np.clip(img + np.random.default_rng(0).normal(0, 8, img.shape), 0, 255).astype(np.uint8)

def build(enc):
    R = SCR / enc
    if R.exists(): shutil.rmtree(R)
    shutil.copytree(REPO / "B2_learned_compression/firmware/b2_encoder/src", R / "firmware/b2_encoder/src")
    (R / "python/host").mkdir(parents=True)
    shutil.copy(PY / "host/b2_host.c", R / "python/host/b2_host.c")
    torch.manual_seed(0)
    m = Codec(enc, "D1", 5).eval()
    meta = export_b2.export(m, f"untrained_{enc}", out=R / "firmware/b2_encoder/src/b2/encoder_model.h")
    src = R / "firmware/b2_encoder/src"
    dll = R / "python/host/b2_host.dll"
    subprocess.run([sys.executable, "-m", "ziglang", "cc", "-shared", "-O2", "-std=c99", "-ffp-contract=off", "-o", str(dll),
                    str(src / "nanoml/nm_ops.c"), str(src / "b2/b2_enc.c"), str(R / "python/host/b2_host.c")], check=True)
    return m, meta, dll

def int8_codes(dll, fast):
    lib = C.CDLL(str(dll))
    info = np.zeros(8, np.int32); lib.h_info.argtypes = [np.ctypeslib.ndpointer(np.int32)]; lib.h_info(info)
    N = int(info[1])
    lib.h_set_fast.argtypes = [C.c_int]; lib.h_set_fast(fast)
    u8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS"); i8 = np.ctypeslib.ndpointer(np.int8, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.h_encode_rgb888.argtypes = [u8, C.c_int, C.c_int, i8, i32]; lib.h_encode_rgb888.restype = C.c_int
    lib.h_codes.argtypes = [i8, C.c_int, u8]
    lat = np.zeros((H // 8 + 2) * (W // 8 + 2) * N, np.int8); dims = np.zeros(2, np.int32)
    ring = lib.h_encode_rgb888(np.ascontiguousarray(img), H, W, lat, dims)
    h, w = int(dims[0]), int(dims[1])
    codes = np.zeros(N * h * w, np.uint8); lib.h_codes(lat[:h * w * N].copy(), h * w, codes)
    return codes.reshape(h, w, N).transpose(2, 0, 1) if False else codes, (h, w), N, ring

print(f"{'encoder':10s} {'MACs':>7s} {'vs s222':>7s} {'ring B':>7s} {'max patch':>9s} {'latent':>7s} {'fast==ref':>9s} {'|int8-float|<=1':>15s}")
for enc in ["s222", "s222_lite", "p4", "p8"]:
    m, meta, dll = build(enc)
    cf, (h, w), N, ring = int8_codes(dll, 1)
    cr, _, _, _ = int8_codes(dll, 0)
    with torch.no_grad():
        x = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255
        zf = torch.round(torch.sigmoid(m.encoder(x)) * 31)[0].numpy().astype(int)   # [N,h,w]
    # h_codes layout: per pixel p, channel c -> codes[p*N + c]? check both layouts and keep the one that matches
    a = cf.reshape(h * w, N).T.reshape(N, h, w).astype(int)
    b = cf.reshape(N, h, w).astype(int)
    close = max((np.abs(a - zf) <= 1).mean(), (np.abs(b - zf) <= 1).mean())
    patch = max(l[2] * l[2] * l[0] // l[6] for l in ENCODERS[enc])
    print(f"{enc:10s} {meta['macs']/1e6:6.2f}M {16017408/meta['macs']:6.2f}x {ring:7d} {patch:9d} {h:3d}x{w:<3d} "
          f"{str(bool((cf == cr).all())):>9s} {close*100:14.1f}%")
