"""Follow the newest B1 board log live (results/b1_*.log), in colour, one line per board event.

    python watch_log.py           # raw IMU stream lines hidden
    python watch_log.py --imu     # show them too

Switches automatically when a newer log appears (e.g. you start live_demo.py after check_axis_live.py).
Read-only: it never touches the USB port, so it runs next to any board tool. Ctrl+C to stop.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
C = dict(G="\033[92m", TEACH="\033[93m", TRAINED="\033[96m", SEGREJECT="\033[90m", ERR="\033[91m",
         INFO="\033[94m", OFF="\033[0m")


def colour(s: str) -> str:
    body = s.split(" ", 1)[1] if " " in s else s
    for k in ("G ", "TEACH", "TRAINED", "SEGREJECT", "ERR", "INFO", "PLAN", "MEM"):
        if body.startswith(k):
            c = C.get(k.strip(), C["INFO"])
            if k == "G ":
                kv = dict(p.split("=", 1) for p in body.split()[1:] if "=" in p)
                body = (f"recognised {kv.get('name', '?'):16s} p={kv.get('p')}  "
                        f"end->label {int(kv.get('t_end_to_label_us', 0)) / 1000:.1f} ms  len={kv.get('len')}")
            return f"{c}{body}{C['OFF']}"
    return body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imu", action="store_true")
    a = ap.parse_args()
    os.system("")                       # enables ANSI colours in the Windows console
    print(f"Watching the newest b1_*.log in {RESULTS}  (Ctrl+C to stop)")
    cur, f, n_imu = None, None, 0
    while True:
        logs = sorted(RESULTS.glob("b1_*.log"), key=lambda p: p.stat().st_mtime)
        if logs and logs[-1] != cur:
            if f:
                f.close()
            cur = logs[-1]; f = open(cur, "rb"); n_imu = 0
            print(f"\n=== {cur.name} ===")
        line = f.readline() if f else b""
        if not line or not line.endswith(b"\n"):
            if line:
                f.seek(-len(line), 1)           # partial line: wait for the rest of it
            time.sleep(0.2)
            continue
        s = line.decode("utf-8", "replace").strip()
        ts, _, rest = s.partition(" ")
        if rest.startswith("I ") and not a.imu:
            n_imu += 1
            if n_imu % 357 == 1:            # ~every 3 s while streaming
                print(f"{C['SEGREJECT']}... raw IMU streaming ({n_imu} samples){C['OFF']}")
            continue
        try:
            t = time.strftime("%H:%M:%S", time.localtime(float(ts)))
        except ValueError:
            t, rest = "", s
        print(f"{t}  {colour(t and ts + ' ' + rest or rest)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
