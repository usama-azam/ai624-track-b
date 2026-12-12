"""ctypes wrapper around the firmware learner compiled for the PC (b1_host.dll).

The DLL is built from exactly the same C sources the Nano runs
(firmware/b1_gesture/src/{nanoml,b1}), so every host sweep uses the device
arithmetic. Build happens automatically on first import (needs `pip install ziglang`).
"""
from __future__ import annotations

import ctypes as C
import subprocess
import sys
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FW_SRC = HERE.parent / "firmware" / "b1_gesture" / "src"
DLL = HERE / "host" / ("b1_host.dll" if sys.platform == "win32" else "libb1_host.so")
SOURCES = [FW_SRC / "nanoml" / "nm_ops.c", FW_SRC / "b1" / "b1_learner.c", HERE / "host" / "b1_host.c"]


def build(force: bool = False) -> None:
    sys.path.insert(0, str(ROOT / "tools"))
    import sync_engine  # noqa: E402
    sync_engine.sync()
    newest = max(p.stat().st_mtime for p in SOURCES + [FW_SRC / "b1" / "b1_learner.h", FW_SRC / "nanoml" / "nm_ops.h"])
    if DLL.exists() and DLL.stat().st_mtime > newest and not force:
        return
    cmd = [sys.executable, "-m", "ziglang", "cc", "-shared", "-O2", "-std=c99", "-ffp-contract=off",
           "-o", str(DLL)] + [str(s) for s in SOURCES]
    print("building", DLL.name)
    subprocess.run(cmd, check=True)


class Cfg(C.Structure):
    _fields_ = [("split", C.c_int), ("bits", C.c_int), ("policy", C.c_int), ("evict", C.c_int),
                ("steps", C.c_int), ("b_new", C.c_int), ("b_rep", C.c_int), ("aug", C.c_int),
                ("imprint", C.c_int), ("lr", C.c_float), ("momentum", C.c_float), ("wd", C.c_float),
                ("seed", C.c_uint32), ("cap_limit", C.c_int),
                ("imprint_margin", C.c_float)]

    def as_dict(self):
        return {k: getattr(self, k) for k, _ in self._fields_}


class Mem(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in ("budget", "params_w", "params_g", "params_v", "acts", "new_raw",
                                           "replay", "used", "entry_bytes", "capacity", "filled",
                                           "n_trainable", "latent_n", "required_min")]

    def as_dict(self):
        return {k: int(getattr(self, k)) for k, _ in self._fields_}


class Stats(C.Structure):
    _fields_ = [("t_total_us", C.c_uint32), ("t_prefix_us", C.c_uint32), ("t_fwd_bwd_us", C.c_uint32),
                ("t_update_us", C.c_uint32), ("t_insert_us", C.c_uint32), ("last_loss", C.c_float),
                ("steps", C.c_int)]


class Learner:
    def __init__(self, blob: bytes):
        build()
        self.lib = C.CDLL(str(DLL))
        L = self.lib
        i8p = np.ctypeslib.ndpointer(np.int8, flags="C_CONTIGUOUS")
        f32p = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        i32p = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        L.h_load.argtypes = [C.c_char_p, C.c_int]
        L.h_info.argtypes = [i32p]
        L.h_configure.argtypes = [C.POINTER(Cfg), C.c_uint32, C.POINTER(Mem)]
        L.h_cfg_default.argtypes = [C.POINTER(Cfg)]
        L.h_predict.argtypes = [i8p, f32p]
        L.h_predict_batch.argtypes = [i8p, C.c_int, i32p]
        L.h_predict_int8_batch.argtypes = [i8p, C.c_int, i32p]
        L.h_add.argtypes = [C.c_int, i8p]
        L.h_train.argtypes = [C.c_int, C.POINTER(Stats)]
        L.h_count_class.argtypes = [C.c_int]
        L.h_get_mem.argtypes = [C.POINTER(Mem)]
        L.h_preprocess.argtypes = [f32p, C.c_int, i8p]
        L.h_pack_roundtrip.argtypes = [i8p, C.c_int, C.c_int, i8p]
        self._blob = bytes(blob)
        rc = L.h_load(self._blob, len(self._blob))
        if rc != 0:
            raise RuntimeError(f"model blob parse failed: {rc}")
        info = np.zeros(32, np.int32)
        L.h_info(info)
        self.n_conv, self.C, self.T, self.n_out, self.n_base, self.n_pool = (int(v) for v in info[:6])

    @staticmethod
    def default_cfg(**kw) -> Cfg:
        build()
        lib = C.CDLL(str(DLL))
        lib.h_cfg_default.argtypes = [C.POINTER(Cfg)]
        c = Cfg()
        lib.h_cfg_default(C.byref(c))
        for k, v in kw.items():
            setattr(c, k, v)
        return c

    def configure(self, cfg: Cfg, budget: int) -> tuple[int, dict]:
        m = Mem()
        rc = self.lib.h_configure(C.byref(cfg), int(budget), C.byref(m))
        return rc, m.as_dict()

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        X = np.ascontiguousarray(X, np.int8)
        out = np.zeros(len(X), np.int32)
        self.lib.h_predict_batch(X, len(X), out)
        return out

    def predict_int8_batch(self, X: np.ndarray) -> np.ndarray:
        X = np.ascontiguousarray(X, np.int8)
        out = np.zeros(len(X), np.int32)
        self.lib.h_predict_int8_batch(X, len(X), out)
        return out

    def logits(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n_out, np.float32)
        self.lib.h_predict(np.ascontiguousarray(x, np.int8), out)
        return out

    def teach(self, cls: int, X: np.ndarray) -> dict:
        for x in X:
            self.lib.h_add(int(cls), np.ascontiguousarray(x, np.int8))
        st = Stats()
        rc = self.lib.h_train(int(cls), C.byref(st))
        if rc != 0:
            raise RuntimeError(f"train failed {rc}")
        return {k: getattr(st, k) for k, _ in Stats._fields_}

    def mem(self) -> dict:
        m = Mem()
        self.lib.h_get_mem(C.byref(m))
        return m.as_dict()

    def preprocess(self, raw: np.ndarray) -> np.ndarray:
        raw = np.ascontiguousarray(raw, np.float32)
        out = np.zeros(self.C * self.T, np.int8)
        self.lib.h_preprocess(raw, len(raw), out)
        return out


def resample(raw: np.ndarray, T: int = 64) -> np.ndarray:
    """Channel-major resampling with the firmware's nm_resample_linear."""
    build()
    lib = C.CDLL(str(DLL))
    f32p = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    lib.h_resample.argtypes = [f32p, C.c_int, C.c_int, f32p, C.c_int]
    raw = np.ascontiguousarray(raw, np.float32)
    out = np.zeros(raw.shape[1] * T, np.float32)
    lib.h_resample(raw, raw.shape[0], raw.shape[1], out, T)
    return out.reshape(raw.shape[1], T)
