"""Build the Colab notebook that trains the fast B2 encoders (2026-12-13).

    python build_notebook.py            -> colab/b2_fast_encoders.ipynb

The notebook embeds the CURRENT python/b2lib.py and python/b2_train.py (%%writefile cells), so it trains exactly
the code in this repo; rebuild it after changing either file. It needs no credentials: DIV2K (train HR, 800 images)
comes from the dataset's ETH Zurich page and Kodak24 from r0k.us, both cached on the user's Google Drive.
Results (checkpoints, results_stage*.json, logs) are written to Drive, so a dropped Colab session loses at most the
encoder that was training (finished ones are skipped on the re-run).
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = HERE.parent / "python"
OUT = HERE / "b2_fast_encoders.ipynb"


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def code(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def build() -> dict:
    lib = (PY / "b2lib.py").read_text(encoding="utf-8")
    drv = (PY / "b2_train.py").read_text(encoding="utf-8")
    cells = [
        md("""
# AI624 B2 — fast encoders for the Nano (Colab)

**Why.** On the Nano 33 BLE Sense the deployed encoder `s222` (16.0 M MACs) takes ~2.9 s per QCIF frame; its first two
layers (full and half resolution) are 2.6 s of that. The candidates below keep the **same latent** (16 channels at
1/8, 18×22, 5 bit = 248 B/channel), so the BLE protocol, rate control and decoders are unchanged — only the encoder
gets cheaper. All three were checked in the firmware's own C encoder on the PC before training (fast == reference
kernel, int8 == float).

| encoder | layers | MACs | vs s222 |
|---|---|---|---|
| s222 (deployed, control) | 5×5/2·16, 3×3/2·24, 3×3/2·32, 1×1·16 | 16.0 M | 1× |
| s222_lite | 3×3/2·8, 3×3/2·24, 3×3/2·32, 1×1·16 | 7.05 M | 2.3× |
| p4 | 4×4/4·16, 3×3/2·32, 1×1·32, 1×1·16 | 3.65 M | 4.4× |
| p8 | 8×8/8·32, 1×1·32, 1×1·16 | 3.04 M | 5.3× |

**Steps** (Runtime → Change runtime type → GPU; run the cells in order):
1. Setup + data (first run downloads ~3.5 GB to your Drive once).
2. **Screening**: every encoder with decoder D2 for 15k steps — the same recipe as the original stage 1, s222
   re-trained as the control on the same GPU. Kaggle T4 needed ~5 min of training per encoder.
3. Train the deployable models (D3, 60k steps + 8k-step 5-bit QAT, ~25 min each) for every encoder in
   `FINAL_ENCODERS`.
4. Download the zip and follow the last cell's instructions on the PC.
"""),
        code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch, os
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "cpus", os.cpu_count())
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> GPU"
"""),
        md("## 1. Configuration + Google Drive"),
        code("""
from google.colab import drive
drive.mount('/content/drive')

DRIVE_ROOT = '/content/drive/MyDrive/ai624_b2'          # everything persistent goes here
RUN = 'fast_encoders'                                    # results folder under DRIVE_ROOT
ENCODERS = 's222,s222_lite,p4,p8'                        # screening set (s222 = control)
STEPS_EXPLORE, STEPS_FINAL, STEPS_QAT = 15000, 60000, 8000

import os
OUT1 = f'{DRIVE_ROOT}/{RUN}/stage1'
OUT2 = f'{DRIVE_ROOT}/{RUN}/stage2'
CACHE = f'{DRIVE_ROOT}/cache'
for d in (OUT1, OUT2, CACHE):
    os.makedirs(d, exist_ok=True)
WORKERS = min(8, os.cpu_count() or 2)
print(OUT1, OUT2, CACHE, 'workers', WORKERS)
"""),
        md("## 2. Code (embedded from the repo: `python/b2lib.py`, `python/b2_train.py`)"),
        code("%%writefile /content/b2lib.py\n" + lib),
        code("%%writefile /content/b2_train.py\n" + drv),
        code("""
!pip install -q lpips pytorch_msssim
import sys; sys.path.insert(0, '/content')
import b2lib
for e in ENCODERS.split(','):
    m = b2lib.Codec(e, 'D2', 5)
    print(f"{e:10s} {m.encoder.macs(144, 176)/1e6:6.2f} M MACs  latent N={m.N}  stride={b2lib.enc_stride(b2lib.ENCODERS[e])}")
"""),
        md("""
## 3. Data
DIV2K train HR (800 PNG, training only) from https://data.vision.ee.ethz.ch/cvl/DIV2K/ and Kodak24 (evaluation only;
the training glob excludes `kodim*`) from https://r0k.us/graphics/kodak/. Both are cached on Drive and copied to the
local disk (reading 800 PNGs straight from Drive is slow).
"""),
        code("""
import os, glob, shutil, subprocess, zipfile, urllib.request

DATA = '/content/data'
TRAIN_DIR, KODAK_DIR = f'{DATA}/DIV2K_train_HR', f'{DATA}/kodak'

zip_path = f'{CACHE}/DIV2K_train_HR.zip'
DIV2K_BYTES = 3_530_603_713                      # size served by the ETH page (checked 2026-12-13)
if not os.path.exists(zip_path) or os.path.getsize(zip_path) != DIV2K_BYTES:
    print('downloading DIV2K train HR (~3.5 GB) to Drive ...')
    subprocess.run(['wget', '-q', '--show-progress', '-c', '-O', zip_path,
                    'https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip'], check=True)
if len(glob.glob(f'{TRAIN_DIR}/*.png')) != 800:
    print('unzipping to local disk ...')
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA)
print('DIV2K zip on Drive:', os.path.getsize(zip_path), 'bytes (complete)')

os.makedirs(f'{CACHE}/kodak', exist_ok=True); os.makedirs(KODAK_DIR, exist_ok=True)
for i in range(1, 25):
    f = f'kodim{i:02d}.png'
    if not os.path.exists(f'{CACHE}/kodak/{f}'):
        urllib.request.urlretrieve(f'https://r0k.us/graphics/kodak/kodak/{f}', f'{CACHE}/kodak/{f}')
    shutil.copy(f'{CACHE}/kodak/{f}', f'{KODAK_DIR}/{f}')

n_train, n_kodak = len(glob.glob(f'{TRAIN_DIR}/*.png')), len(glob.glob(f'{KODAK_DIR}/*.png'))
print('DIV2K train images:', n_train, ' Kodak images:', n_kodak)
assert n_train == 800 and n_kodak == 24
"""),
        md("""
## 4. Screening (decoder D2, 15k steps each — same recipe as the original stage 1)
Finished encoders are stored in `results_stage1.json` on Drive and skipped if you re-run this cell.
"""),
        code("""
!cd /content && python b2_train.py --stage 1 --train-dir "{TRAIN_DIR}" --kodak "{KODAK_DIR}" --out "{OUT1}" --encoders {ENCODERS} --steps-explore {STEPS_EXPLORE} --workers {WORKERS}
"""),
        code("""
import json
r = json.load(open(f'{OUT1}/results_stage1.json'))
CYC_PER_MAC, F_CPU = 12.0, 64e6        # measured on the Nano for s222 (fast kernel, BLE on): 2.99 s / 16.0 M MACs
rows = []
for name, v in r.items():
    if name == 'jpeg':
        continue
    ps = {x['k']: x['psnr'] for x in v['kodak']}
    N = max(ps)
    rows.append((v['enc'], v['device']['enc_macs_qcif'], ps[1], ps[3], ps[6], ps[N], v['summary']['lpips_full']))
ref = {e: (k3, k6, kN) for e, _, _, k3, k6, kN, _ in rows}.get('s222')
print(f"{'encoder':10s} {'MACs':>7s} {'est. encode':>11s} {'k=1':>6s} {'k=3':>6s} {'k=6':>6s} {'k=16':>6s} {'LPIPS16':>7s}  dPSNR vs s222 (k=3/6/16)")
for e, macs, k1, k3, k6, kN, lp in sorted(rows, key=lambda t: -t[1]):
    d = f"{k3-ref[0]:+.2f} / {k6-ref[1]:+.2f} / {kN-ref[2]:+.2f}" if ref else ''
    print(f"{e:10s} {macs/1e6:6.2f}M {macs*CYC_PER_MAC/F_CPU:9.2f} s {k1:6.2f} {k3:6.2f} {k6:6.2f} {kN:6.2f} {lp:7.3f}  {d}")
print('\\nOriginal stage 1 (Kaggle T4) s222 D2: k=3 24.04, k=6 24.97, k=16 25.06 dB')
print("'est. encode' assumes s222's measured 12 cycles/MAC; small 1x1 layers can be slower per MAC - measure on the board.")
"""),
        md("""
## 5. Deployable models (D3, 60k steps + 5-bit QAT 8k steps) for every encoder in `FINAL_ENCODERS`
Trained one after another; each takes ~25 min (incl. loading the images). Finished encoders are recorded in
`results_stage2.json` on Drive and skipped, so after a disconnect just run this cell again (only the encoder that was
training is lost). Coming back in a new session: run the cells of sections 1-3 (config, code, data) first; the
screening (section 4) is already done and can be skipped.
"""),
        code("""
FINAL_ENCODERS = 'p4,p8,s222_lite,s222'   # p4 is already done -> skipped; s222 = same-GPU control
for enc in FINAL_ENCODERS.split(','):
    print('=' * 20, enc, '=' * 20, flush=True)
    !cd /content && python b2_train.py --stage 2 --enc {enc} --final-dec D3 --only final,qat --qat-bits 5 --train-dir "{TRAIN_DIR}" --kodak "{KODAK_DIR}" --out "{OUT2}" --steps-final {STEPS_FINAL} --steps-qat {STEPS_QAT} --workers {WORKERS}
"""),
        code("""
import json, sys
sys.path.insert(0, '/content'); import b2lib
r2 = json.load(open(f'{OUT2}/results_stage2.json'))
print(f"{'model':22s} {'MACs':>6s} {'k=1':>6s} {'k=3':>6s} {'k=6':>6s} {'k=16':>6s} {'LPIPS16':>7s} {'MS-SSIM16':>9s}")
for name, v in sorted(r2.items()):
    rows = v.get('after_qat') or v.get('kodak')
    ps = {x['k']: x for x in rows}; N = max(ps)
    macs = b2lib.Codec(v['enc'], 'D1', 5).encoder.macs(144, 176) / 1e6
    print(f"{name:22s} {macs:5.1f}M {ps[1]['psnr']:6.2f} {ps[3]['psnr']:6.2f} {ps[6]['psnr']:6.2f} {ps[N]['psnr']:6.2f} "
          f"{ps[N].get('lpips', -1):7.3f} {ps[N].get('ms_ssim', -1):9.3f}")
print('\\nKaggle T4 run (previously deployed): qat_s222_D3_b5  16.0M  19.58  25.06  26.67  27.89  0.323  0.952')
"""),
        md("## 6. Package the results"),
        code("""
import shutil
zip_base = f'{DRIVE_ROOT}/{RUN}_results'
shutil.make_archive(zip_base, 'zip', f'{DRIVE_ROOT}/{RUN}')
print('wrote', zip_base + '.zip')
from google.colab import files
files.download(zip_base + '.zip')
"""),
        md("""
## 7. On the PC (repo root)
1. Unzip into `B2_learned_compression/runs/stage3_fast/` (you get `stage1/` and `stage2/`).
2. Tell Claude Code it is there. The deploy step is: `python export_b2.py --ckpt
   ../runs/stage3_fast/stage2/qat_<enc>_D3_b5/model.pt` (rewrites the firmware's `encoder_model.h`), compile +
   upload B2, `b2_device_check.py` (board == host bit-exact, `PROFILE` encode time), then the viewer with
   `--ckpt ../runs/stage3_fast/stage2/qat_<enc>_D3_b5/model.pt`.
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=1), encoding="utf-8")
    print("wrote", OUT)
