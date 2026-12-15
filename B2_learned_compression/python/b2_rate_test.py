"""BLE streaming frame rate and link drops, phase by phase (2026-12-13/14; numbers in README_B2 "Frame rate").

Streams over BLE for --seconds per phase with the given board commands, counts the frames that arrive and the link
drops (reconnecting after each), and logs the board's #BLE lines from USB (so the USB port must be free: close the
Serial Monitor and the viewer).

    python b2_rate_test.py --seconds 180 "s222=ENC 0;K 12" "p8=ENC 1;K 12"
    python b2_rate_test.py --seconds 90 "no overlap=OVERLAP 0" "overlap=OVERLAP 1"

A phase is  label=cmd1;cmd2;...  (any firmware commands, see b2_encoder.ino). Default: one phase with the defaults.
"""
from __future__ import annotations

import argparse
import queue
import threading
import time

import serial

from b2_link import BleLink, find_serial

T0 = time.time()


def log(*a):
    print(f"{time.time() - T0:7.1f}s", *a, flush=True)


def usb_reader(port: str, stop: threading.Event):
    """print the board's #BLE lines; survives the board resetting (the USB port re-enumerates)"""
    ser, buf = serial.Serial(port, 115200, timeout=0.1), b""
    while not stop.is_set():
        try:
            buf += ser.read(4096)
        except Exception:  # noqa: BLE001
            log("USB port lost (board reset?)")
            try:
                ser.close()
            except Exception:  # noqa: BLE001
                pass
            while not stop.is_set():
                time.sleep(1)
                try:
                    ser = serial.Serial(port, 115200, timeout=0.1); log("USB port back"); break
                except Exception:  # noqa: BLE001
                    pass
            continue
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.decode(errors="replace").strip()
            if line.startswith("#BLE"):
                log("USB", line)


def run(label: str, cmds: list[str], seconds: int):
    link = BleLink(); frames, drops, t_end = 0, 0, time.time() + seconds
    for c in cmds:
        link.send(c)
    link.send("STREAM 1")
    while time.time() < t_end:
        try:
            if link.q.get(timeout=0.5)[0] == "frame":
                frames += 1
        except queue.Empty:
            pass
        if not link.connected:
            drops += 1; log(label, "link lost -> reconnect")
            time.sleep(2)
            try:
                link.reconnect()
                for c in cmds:
                    link.send(c)
                link.send("STREAM 1")
            except Exception as e:  # noqa: BLE001
                log("reconnect failed", e); time.sleep(3)
    try:
        link.send("STREAM 0")
    except Exception:  # noqa: BLE001
        pass
    link.close()
    log(f"RESULT {label}: {frames} frames in {seconds} s ({frames / seconds:.2f} fps), {drops} link drops")
    time.sleep(4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phases", nargs="*", default=["defaults="], help="label=cmd1;cmd2;...")
    ap.add_argument("--seconds", type=int, default=150, help="streaming time per phase")
    ap.add_argument("--port", default=None, help="USB serial port of the board (default: auto)")
    a = ap.parse_args()
    stop = threading.Event()
    threading.Thread(target=usb_reader, args=(a.port or find_serial(), stop), daemon=True).start()
    for ph in a.phases:
        label, cmds = ph.split("=", 1)
        run(label, [c for c in cmds.split(";") if c], a.seconds)
    stop.set(); time.sleep(0.3)


if __name__ == "__main__":
    main()
