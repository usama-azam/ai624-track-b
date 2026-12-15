"""B2 on-device numbers + bit-exact host/device agreement (board on USB, Serial Monitor closed).

    python b2_device_check.py                # INFO, MEM, PROFILE (fast/ref kernel, cache on/off), agreement x3
    python b2_device_check.py --no-ref       # skip the slow reference-kernel profile

Agreement: `BOTH` makes the board capture ONE frame, send it raw and send its codes. The host runs the same
C encoder (b2c, compiled from the sketch's own sources) on the raw frame; every code must match.
Writes results/b2_device_check_<time>.json and results/b2_device_frame.png (camera | decoded k=3 | decoded k=N).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import b2c
from b2_link import SerialLink

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"


def wait(link, kinds, prefix=None, timeout=40.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            item = link.q.get(timeout=0.5)
        except Exception:
            continue
        if item[0] == "text":
            if prefix and item[1].startswith(prefix):
                return item
            if not prefix or not item[1].startswith("#"):
                print("  dev:", item[1])
            continue
        if item[0] in kinds:
            return item
    raise TimeoutError(f"no {prefix or kinds} within {timeout}s")


def cmd_json(link, cmd, prefix, timeout=40.0, tries=3):
    for _ in range(tries):
        link.send(cmd)
        try:
            line = wait(link, (), prefix, timeout)[1]
            return json.loads(line[len(prefix):].strip())
        except TimeoutError:
            print("  retry", cmd)
    raise TimeoutError(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--model", type=int, default=0, help="0 = main encoder (s222), 1 = fast encoder (p8): ENC on the board")
    ap.add_argument("--ckpt", default="", help="decoder for the preview (default: the one matching --model)")
    a = ap.parse_args()
    a.ckpt = a.ckpt or str(HERE.parent / ("runs/stage3_fast/stage2/qat_p8_D3_b5/model.pt" if a.model else
                                          "runs/stage2/b2_out/qat_s222_D3_b5/model.pt"))
    link = SerialLink(a.port)
    time.sleep(2.0)
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": a.model}
    link.send(f"ENC {a.model}"); wait(link, (), "#OK")
    out["info"] = cmd_json(link, "INFO", "#INFO"); print("INFO", out["info"])
    out["mem"] = cmd_json(link, "MEM", "#MEM"); print("MEM", out["mem"])
    prof = []
    for kernel, icache in [("fast", 1), ("fast", 1), ("fast", 0)] + ([] if a.no_ref else [("ref", 1)]):
        link.send(f"KERNEL {kernel}"); wait(link, (), "#OK")
        link.send(f"ICACHE {icache}"); wait(link, (), "#OK")
        p = cmd_json(link, "PROFILE", "#PROFILE", timeout=60)
        prof.append(p)
        print(f"PROFILE kernel={kernel} icache={icache}: capture {p['capture_us']/1e3:.0f} ms, encode {p['encode_us']/1e3:.0f} ms, "
              f"{p['cycles_per_mac']:.2f} cycles/MAC, payload {p['payload_all']} B")
    link.send("KERNEL fast"); wait(link, (), "#OK"); link.send("ICACHE 1"); wait(link, (), "#OK")
    out["profile"] = prof

    enc = b2c.Int8Encoder(a.model)
    N, bits = enc.N, enc.bits
    agree = []
    last = None
    for i in range(a.frames):
        link.send("BOTH")
        _, hr, raw, *_ = wait(link, ("raw",), timeout=60)
        _, hl, payload, *_ = wait(link, ("frame",), timeout=60)
        h, w = hl.get("H") or hl.get("lat_h"), hl.get("W") or hl.get("lat_w")
        dev = b2c.unpack(payload, N, N, bits, h, w)
        host = enc.codes_rgb565(raw)
        same = int((dev == host).sum()); tot = dev.size
        agree.append(dict(frame=i, codes=tot, identical=same, max_abs_diff=int(np.abs(dev.astype(int) - host).max()),
                          payload_bytes=len(payload)))
        print(f"agreement frame {i}: {same}/{tot} codes identical")
        last = (raw, dev)
    out["agreement"] = agree
    link.close()

    try:   # visual sanity check of the last frame through the trained decoder
        import torch
        from PIL import Image
        from export_b2 import load_ckpt
        from b2lib import tail_drop
        m = load_ckpt(a.ckpt)
        L = (1 << bits) - 1
        z = torch.from_numpy(last[1].astype(np.float32) / L).unsqueeze(0)
        cam = b2c.rgb565_to_rgb888(last[0])
        tiles = [cam]
        with torch.no_grad():
            for k in (3, N):
                rec = m.decoder(tail_drop(z, k))[0].clamp(0, 1).permute(1, 2, 0).numpy()
                tiles.append((rec[:cam.shape[0], :cam.shape[1]] * 255).round().astype(np.uint8))
        Image.fromarray(np.concatenate(tiles, 1)).resize((cam.shape[1] * 3 * 2, cam.shape[0] * 2), Image.NEAREST) \
            .save(RES / "b2_device_frame.png")
        print("wrote", RES / "b2_device_frame.png", "(camera | k=3 | k=N)")
    except Exception as e:  # noqa: BLE001
        print("decode preview skipped:", e)

    f = RES / f"b2_device_check_{time.strftime('%Y%m%d_%H%M%S')}.json"
    f.write_text(json.dumps(out, indent=1))
    print("wrote", f)


if __name__ == "__main__":
    main()
