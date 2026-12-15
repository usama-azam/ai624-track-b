"""Host build of the firmware int8 encoder (b2_host.dll) + payload unpacking.

The DLL is compiled from the SAME C files as the Nano sketch together with the
current encoder_model.h, so latents computed here are what the board sends.
Rebuild after every export_b2.py (done automatically when the header is newer).
"""
from __future__ import annotations

import ctypes as C
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FW = HERE.parent / "firmware" / "b2_encoder" / "src"
DLL = HERE / "host" / "b2_host.dll"
SRCS = [FW / "nanoml" / "nm_ops.c", FW / "b2" / "b2_enc.c", HERE / "host" / "b2_host.c"]
DEPS = SRCS + [FW / "b2" / "encoder_model.h", FW / "b2" / "encoder_model_fast.h", FW / "b2" / "b2_enc.h", FW / "nanoml" / "nm_ops.h"]


def build(force=False):
    sys.path.insert(0, str(ROOT / "tools"))
    import sync_engine
    sync_engine.sync()
    if DLL.exists() and not force and DLL.stat().st_mtime > max(p.stat().st_mtime for p in DEPS):
        return
    subprocess.run([sys.executable, "-m", "ziglang", "cc", "-shared", "-O2", "-std=c99", "-ffp-contract=off",
                    "-o", str(DLL)] + [str(s) for s in SRCS], check=True)


class Int8Encoder:
    def __init__(self, model: int = 0):
        """model 0 = main encoder (encoder_model.h), 1 = fast encoder (encoder_model_fast.h), as ENC on the board."""
        build()
        self.lib = C.CDLL(str(DLL))
        self.lib.h_set_model(int(model))
        info = np.zeros(8, np.int32)
        self.lib.h_info.argtypes = [np.ctypeslib.ndpointer(np.int32)]
        self.lib.h_info(info)
        self.n_layers, self.N, self.bits = int(info[0]), int(info[1]), int(info[2])
        u8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
        i8 = np.ctypeslib.ndpointer(np.int8, flags="C_CONTIGUOUS")
        i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        for f in ("h_encode_rgb888", "h_encode_rgb565"):
            getattr(self.lib, f).argtypes = [u8, C.c_int, C.c_int, i8, i32]
        self.lib.h_codes.argtypes = [i8, C.c_int, u8]

    def codes_rgb888(self, img: np.ndarray, stride: int = 8) -> np.ndarray:
        """img HxWx3 uint8 -> codes [N, h, w] uint8 (exactly the device's b-bit values)."""
        H, W, _ = img.shape
        lat = np.zeros((H // stride + 2) * (W // stride + 2) * self.N, np.int8)
        dims = np.zeros(2, np.int32)
        self.lib.h_encode_rgb888(np.ascontiguousarray(img, np.uint8), H, W, lat, dims)
        return self._codes(lat, dims)

    def codes_rgb565(self, frame: bytes, H=144, W=176, stride: int = 8) -> np.ndarray:
        lat = np.zeros((H // stride + 2) * (W // stride + 2) * self.N, np.int8)
        dims = np.zeros(2, np.int32)
        self.lib.h_encode_rgb565(np.frombuffer(frame, np.uint8).copy(), H, W, lat, dims)
        return self._codes(lat, dims)

    def _codes(self, lat, dims):
        h, w = int(dims[0]), int(dims[1])
        codes = np.zeros(self.N * h * w, np.uint8)
        self.lib.h_codes(lat[:h * w * self.N].copy(), h * w, codes)
        return codes.reshape(self.N, h, w)


def unpack(payload: bytes, N: int, k: int, bits: int, h: int, w: int) -> np.ndarray:
    """inverse of b2_pack: returns codes [N, h, w] with channels >= k set to 0."""
    HW = h * w
    cb = (HW * bits + 7) // 8
    out = np.zeros((N, HW), np.uint8)
    for c in range(k):
        bitsarr = np.unpackbits(np.frombuffer(payload[c * cb:(c + 1) * cb], np.uint8), bitorder="little")
        vals = bitsarr[:HW * bits].reshape(HW, bits)
        out[c] = (vals * (1 << np.arange(bits))).sum(1)
    return out.reshape(N, h, w)


def rgb565_to_rgb888(frame: bytes, H=144, W=176) -> np.ndarray:
    a = np.frombuffer(frame, np.uint8).reshape(H, W, 2).astype(np.uint16)
    v = (a[..., 0] << 8) | a[..., 1]
    r = (v >> 11) & 0x1F; g = (v >> 5) & 0x3F; b = v & 0x1F
    return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1).astype(np.uint8)
