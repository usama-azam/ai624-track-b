"""Build + push a self-contained Kaggle GPU kernel for a B2 training stage.

    python build_kernel.py --stage 1 --push
    python build_kernel.py --stage 2 --enc mcucoder --final-dec D3 --push
    kaggle kernels status <user>/ai624-b2-stage1
    kaggle kernels output <user>/ai624-b2-stage1 -p ../runs/stage1

The kernel concatenates python/b2lib.py + python/b2_train.py, installs lpips and
pytorch_msssim, finds DIV2K and Kodak24 under /kaggle/input and runs the stage.
Kodak is used ONLY for evaluation (the training glob excludes kodim*.png).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = HERE.parent / "python"
TRAIN_DS = "soumikrakshit/div2k-high-resolution-images"
KODAK_DS = "drxinchengzhu/kodak24"

PRELUDE = '''
import subprocess, sys, glob, os
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lpips", "pytorch_msssim"], check=False)
def _find_dir(pattern):
    hits = glob.glob(pattern, recursive=True)
    return os.path.dirname(hits[0]) if hits else None
TRAIN_DIR = _find_dir("/kaggle/input/**/DIV2K_train_HR/*.png")
KODAK_DIR = _find_dir("/kaggle/input/**/kodim01.png")
print("train:", TRAIN_DIR, "kodak:", KODAK_DIR, flush=True)
'''


def build(stage: int, args: list[str], user: str, seed: str = "") -> Path:
    lib = (PY / "b2lib.py").read_text()
    drv = (PY / "b2_train.py").read_text()
    drv = drv.replace("from b2lib import (ENCODERS, Codec, CropDataset, Metrics, enc_stride, eval_codec, jpeg_curve, load_kodak,\n"
                      "                   make_decoder, quantize_latent, streaming_sram, tail_drop)\n", "")
    drv = drv.replace('if __name__ == "__main__":\n    main()', "")
    seed_code = ""
    if seed:   # finished runs from a previous version: the driver skips any name already in results
        seed_code = (f"os.makedirs('/kaggle/working/b2_out', exist_ok=True)\n"
                     f"open('/kaggle/working/b2_out/results_stage{stage}.json', 'w').write({Path(seed).read_text()!r})\n")
    call = seed_code + f'''
sys.argv = ["b2_train.py", "--stage", "{stage}", "--train-dir", TRAIN_DIR, "--kodak", KODAK_DIR,
            "--out", "/kaggle/working/b2_out"] + {args!r}
main()
'''
    lib = lib.replace("from __future__ import annotations\n", "")
    drv = drv.replace("from __future__ import annotations\n", "")
    code = "from __future__ import annotations\n" + PRELUDE + "\n# ---- b2lib.py ----\n" + lib + "\n# ---- b2_train.py ----\n" + drv + call
    d = HERE / f"stage{stage}"
    d.mkdir(exist_ok=True)
    (d / "kernel.py").write_text(code)
    meta = dict(id=f"{user}/ai624-b2-stage{stage}", title=f"ai624-b2-stage{stage}", code_file="kernel.py",
                language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False,
                enable_internet=True, dataset_sources=[TRAIN_DS, KODAK_DS], competition_sources=[], kernel_sources=[],
                machine_shape="NvidiaTeslaT4")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--user", default="usamaazam9")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--seed-results", default="", help="results_stage*.json of finished runs to skip")
    a, rest = ap.parse_known_args()
    d = build(a.stage, rest, a.user, a.seed_results)
    print("built", d)
    if a.push:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(d)], check=True)


if __name__ == "__main__":
    main()
