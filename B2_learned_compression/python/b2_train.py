"""B2 training / evaluation driver (runs on a Kaggle GPU, or locally for smoke tests).

stage1: baseline + encoder exploration (incl. the GDN "different idea"), JPEG curve
stage2: CNN decoder-capacity ablation D1..D4 (encoder arch, latent shape, payload fixed,
        encoder trained jointly with each), final configuration, alternative
        (transformer) decoder on the frozen final latent, QAT of the final model.

    python b2_train.py --stage 1 --train-dir <DIV2K> --kodak <kodak dir> --out out --steps-explore 15000
    python b2_train.py --stage 2 --enc mcucoder --final-dec D3 ...
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from b2lib import (ENCODERS, Codec, CropDataset, Metrics, enc_stride, eval_codec, jpeg_curve, load_kodak,
                   make_decoder, quantize_latent, streaming_sram, tail_drop)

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
    ap.add_argument("--qat-bits", default="", help="stage 2 QAT latent bit widths, e.g. 5 (default: --bits, 4, 6)")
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
            qbits = [int(b) for b in a.qat_bits.split(",")] if a.qat_bits else [a.bits, 4, 6]
            for bits in qbits:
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


if __name__ == "__main__":
    main()
