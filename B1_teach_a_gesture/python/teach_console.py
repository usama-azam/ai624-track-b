"""Live teach-and-recognise console (Task 5 integration / demo).

The host only sends the label of the gesture being taught and displays results;
capture, segmentation, training and recognition all run on the Nano.

    python teach_console.py            # auto-detect the board
Commands at the prompt:
    teach <id|name>    e.g. 'teach 18' or 'teach twist_cw'  -> perform it 5 times
    list               gesture ids          info / mem      board status
    reset              forget everything taught (back to pre-trained)
    cfg k=v ...        e.g. 'cfg split=3 bits=4'
    axis ax ay az gx gy gz | seg on off on_ms off_ms [refract_ms min_ms]
    quit
All board output is also logged to results/b1_live_<timestamp>.log
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import data6dmg as D
from b1_serial import Board

HERE = Path(__file__).resolve().parent


def reader(b: Board, log, stop):
    while not stop.is_set():
        s = b.readline(0.2)
        if not s:
            continue
        log.write(f"{time.time():.3f} {s}\n"); log.flush()
        if s.startswith("G "):
            kv = dict(p.split("=", 1) for p in s.split()[1:] if "=" in p)
            print(f"\n  >>> {kv.get('name', '?'):16s} p={kv.get('p')}  len={kv.get('len')}  "
                  f"end->label {int(kv.get('t_end_to_label_us', 0)) / 1000:.1f} ms "
                  f"(+{kv.get('t_end_detect_ms')} ms end detection)")
        elif s.startswith(("TEACHING", "TRAINED", "TEACHMODE", "SEGREJECT", "ERR", "PLAN", "INFO", "MEM", "OK", "CFGDONE")):
            print("\n  " + s)


def main():
    b = Board(sys.argv[1] if len(sys.argv) > 1 else None)
    out = HERE.parent / "results"; out.mkdir(exist_ok=True)
    log = open(out / f"b1_live_{time.strftime('%Y%m%d_%H%M%S')}.log", "w")
    stop = threading.Event()
    th = threading.Thread(target=reader, args=(b, log, stop), daemon=True); th.start()
    b.send("LIVE 1"); b.send("INFO")
    print(__doc__)
    try:
        while True:
            line = input("b1> ").strip()
            if not line:
                continue
            w = line.split()
            if w[0] == "quit":
                break
            if w[0] == "list":
                for i, g in enumerate(D.GESTURES):
                    print(f"  {i:2d} {g}{'  (taught on device)' if i >= D.N_BASE else ''}")
                continue
            if w[0] == "teach":
                cls = int(w[1]) if w[1].isdigit() else D.GESTURES.index(w[1])
                b.send(f"TEACH {cls}")
                print(f"  perform '{D.GESTURES[cls]}' {D.N_TEACH} times, pausing briefly between repetitions")
            elif w[0] == "reset":
                b.send("RESET")
            elif w[0] in ("info", "mem"):
                b.send(w[0].upper())
            else:
                b.send(" ".join([w[0].upper()] + w[1:]))
    finally:
        stop.set(); time.sleep(0.3); b.close(); log.close()


if __name__ == "__main__":
    main()
