"""Measure delivered application-payload throughput (BLE or serial), and run the
bitrate-control sweep (Task 10): for several imposed budgets, record the prefix length
sent, payload bytes, achieved frame rate, and per-stage latency.

    python measure_link.py --link ble tput --ms 10000
    python measure_link.py --link ble sweep --budgets 4000 3000 2000 1000 500 --seconds 20
Results -> results/b2_link_<time>.json
"""
from __future__ import annotations

import argparse
import json
import queue
import time
from pathlib import Path

import numpy as np

from b2_link import BleLink, SerialLink

HERE = Path(__file__).resolve().parent


def tput(link, ms):
    link.send(f"TPUT {ms}")
    got, t_first, t_last, dev = 0, None, None, None
    end = time.time() + ms / 1000 + 8
    while time.time() < end:
        try:
            m = link.q.get(timeout=0.5)
        except queue.Empty:
            continue
        if m[0] == "tput":
            got += m[1]; t_first = t_first or m[2]; t_last = m[2]
        elif m[0] == "text" and m[1].startswith("#TPUT"):
            dev = json.loads(m[1][m[1].index("{"):])
            if link.kind == "serial":
                break
    delivered = got / (t_last - t_first) if t_first and t_last and t_last > t_first else 0
    return dict(link=link.kind, delivered_bytes=got, delivered_Bps=delivered, device=dev,
                mtu=getattr(link, "mtu", None))


def sweep(link, budgets, seconds, fps_target, rows=None):
    """rows: list filled in place, so the finished budgets survive a failure later in the sweep"""
    link.send(f"FPS {fps_target}")
    rows = [] if rows is None else rows
    for bw in budgets:
        link.send(f"BW {bw}"); time.sleep(0.5)
        while not link.q.empty():
            link.q.get_nowait()
        link.send("STREAM 1")
        frames, t_end = [], time.time() + seconds
        while time.time() < t_end:
            try:
                m = link.q.get(timeout=0.5)
            except queue.Empty:
                continue
            if m[0] == "frame":
                _, hdr, payload, t0, t1 = m
                frames.append(dict(k=hdr["k"], bytes=len(payload), cap=hdr["cap_us"] / 1e3, enc=hdr["enc_us"] / 1e3,
                                   tx=(t1 - t0) * 1e3, t=t1))
        link.send("STREAM 0"); time.sleep(1.0)
        if len(frames) > 1:
            fps = (len(frames) - 1) / (frames[-1]["t"] - frames[0]["t"])
            rows.append(dict(bw=bw, frames=len(frames), fps=fps, k=float(np.mean([f["k"] for f in frames])),
                             payload=float(np.mean([f["bytes"] for f in frames])),
                             bpp=float(np.mean([f["bytes"] for f in frames])) * 8 / (144 * 176),
                             capture_ms=float(np.mean([f["cap"] for f in frames])),
                             encode_ms=float(np.mean([f["enc"] for f in frames])),
                             transmit_ms=float(np.mean([f["tx"] for f in frames]))))
            print(rows[-1])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--link", default="serial", choices=["serial", "ble"])
    ap.add_argument("--port", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tput"); t.add_argument("--ms", type=int, default=10000)
    s = sub.add_parser("sweep"); s.add_argument("--budgets", type=int, nargs="+", default=[4000, 3000, 2000, 1500, 1000, 500])
    s.add_argument("--seconds", type=float, default=20); s.add_argument("--fps-target", type=float, default=1.0)
    a = ap.parse_args()
    link = BleLink() if a.link == "ble" else SerialLink(a.port)
    rows, err = [], None
    try:
        res = tput(link, a.ms) if a.cmd == "tput" else sweep(link, a.budgets, a.seconds, a.fps_target, rows)
    except Exception as e:  # noqa: BLE001 - keep the budgets that finished
        if a.cmd != "sweep":
            raise
        err = f"{type(e).__name__}: {e}"
        print("sweep stopped early:", err)
        res = dict(rows=rows, error=err)
    finally:
        link.close()
    print(json.dumps(res, indent=1))
    out = HERE.parent / "results"; out.mkdir(exist_ok=True)
    (out / f"b2_link_{a.cmd}_{a.link}_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
