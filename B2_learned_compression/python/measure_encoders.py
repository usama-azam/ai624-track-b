"""Week 2: measure EVERY explored encoder on the real board (not only MACs on paper).

For each stage-1 encoder (int8, post-training quantised; latency and memory do not depend on the weights):
export the header -> compile + upload the full firmware (camera + encoder + BLE) -> b2_device_check.py
(INFO, MEM, PROFILE, bit-exact agreement on one live frame). At the end the deployed encoder
(qat_s222_D3_b5) is exported, uploaded and checked again, so the board is left as it was.

    python measure_encoders.py                      # all deployable stage-1 encoders, port COM4
    python measure_encoders.py --only s222_dw mcucoder
Writes results/b2_encoders_on_board_<time>.json (+ .log with the compiler and check output).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from export_b2 import export, load_ckpt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results"
SKETCH = ROOT / "firmware" / "b2_encoder"
CLI = r"C:\Program Files\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe"
FQBN = "arduino:mbed_nano:nano33ble"
ENCODERS = ["mcucoder", "mcu_n16", "s222", "s222_dw", "mcu_s16_n48"]       # mcu_gdn: GDN is not int8-deployable
DEPLOYED = ROOT / "runs/stage2/b2_out/qat_s222_D3_b5/model.pt"


def sh(cmd, log, timeout=3600):
    log.write("\n$ " + " ".join(map(str, cmd)) + "\n"); log.flush()
    p = subprocess.run(list(map(str, cmd)), capture_output=True, text=True, timeout=timeout)
    log.write(p.stdout + p.stderr); log.flush()
    return p.returncode, p.stdout + p.stderr


def build_upload(port, log):
    t0 = time.time()
    rc, out = sh([CLI, "compile", "--fqbn", FQBN, "--upload", "-p", port, SKETCH], log)
    flash = re.search(r"Sketch uses (\d+) bytes", out); ram = re.search(r"Global variables use (\d+) bytes", out)
    return dict(ok=rc == 0, build_s=round(time.time() - t0, 1), flash_bytes=int(flash.group(1)) if flash else None,
                static_ram_bytes=int(ram.group(1)) if ram else None)


def device_check(port, ckpt, log):
    before = set(RES.glob("b2_device_check_*.json"))
    time.sleep(4)                                           # board reboots after the upload
    rc, out = sh([sys.executable, HERE / "b2_device_check.py", "--port", port, "--no-ref", "--frames", "1",
                  "--ckpt", ckpt], log, timeout=600)
    new = sorted(set(RES.glob("b2_device_check_*.json")) - before)
    return (json.loads(new[-1].read_text()) | {"file": new[-1].name}) if new else {"error": out[-800:]}


def measure(tag, ckpt, port, log):
    print(f"\n=== {tag}: export", flush=True)
    meta = export(load_ckpt(ckpt), tag)
    print(f"    compile + upload (a few minutes) ...", flush=True)
    b = build_upload(port, log)
    print(f"    build ok={b['ok']} flash={b['flash_bytes']} static RAM={b['static_ram_bytes']} ({b['build_s']} s)", flush=True)
    r = dict(tag=tag, enc=meta["enc"], N=meta["N"], bits=meta["bits"], latent=meta["latent"], macs=meta["macs"],
             ring_bytes=meta["ring_bytes"], weight_bytes=sum(l["w_bytes"] for l in meta["layers"]), build=b)
    if not b["ok"]:
        return r
    chk = device_check(port, ckpt, log)
    r["check"] = chk
    if "profile" in chk:
        p = [x for x in chk["profile"] if x] if chk["profile"] else []
        fast = [x for x in p][:2]                           # the first two PROFILE runs are fast kernel, I-cache on
        r["encode_ms"] = round(min(x["encode_us"] for x in fast) / 1e3, 1)
        r["capture_ms"] = round(min(x["capture_us"] for x in fast) / 1e3, 1)
        r["cycles_per_mac"] = round(min(x["cycles_per_mac"] for x in fast), 2)
        r["encode_ms_icache_off"] = round(p[2]["encode_us"] / 1e3, 1) if len(p) > 2 else None
        r["mem"] = chk.get("mem")
        a = chk.get("agreement", [{}])[0]
        r["agreement"] = f"{a.get('identical')}/{a.get('codes')}"
        print(f"    encode {r['encode_ms']} ms, {r['cycles_per_mac']} cycles/MAC, codes identical {r['agreement']}", flush=True)
    else:
        print("    device check failed - see the log", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    tag = time.strftime("%Y%m%d_%H%M%S")
    log = open(RES / f"b2_encoders_on_board_{tag}.log", "w", encoding="utf-8")
    out = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), port=a.port, note="stage-1 encoders, int8 PTQ export, "
               "full firmware (camera + encoder + BLE); fast kernel, I-cache on", encoders=[])
    f = RES / f"b2_encoders_on_board_{tag}.json"
    try:
        for e in a.only or ENCODERS:
            ck = ROOT / f"runs/stage1/b2_out/explore_{e}_D2/model.pt"
            out["encoders"].append(measure(f"explore_{e}_D2", ck, a.port, log))
            f.write_text(json.dumps(out, indent=1))
    finally:
        print("\n=== restoring the deployed encoder qat_s222_D3_b5", flush=True)
        out["restored"] = measure("qat_s222_D3_b5", DEPLOYED, a.port, log)
        f.write_text(json.dumps(out, indent=1))
        log.close()
    print("\n  encoder        MACs     ring B  weights B  flash B   static RAM B  encode ms  cyc/MAC  codes identical")
    for r in out["encoders"] + [out["restored"]]:
        b = r["build"]
        print(f"  {r['enc']:13s} {r['macs'] / 1e6:6.2f}M {r['ring_bytes']:7d} {r['weight_bytes']:9d} {b['flash_bytes'] or 0:8d}"
              f" {b['static_ram_bytes'] or 0:12d} {r.get('encode_ms', '-'):>9} {r.get('cycles_per_mac', '-'):>8} {r.get('agreement', '-')}")
    print("wrote", f)


if __name__ == "__main__":
    main()
