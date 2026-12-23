"""Teach ONE gesture on the board and test it straight away (practice / a quick check of a single gesture).

Everything runs on the Nano, as in live_demo.py; this script only prompts and scores.

    python teach_one.py                          # reset to the pre-trained model, teach twist_cw, test it 5 times
    python teach_one.py --gesture twist_ccw      # another gesture (name or id; see: python teach_console.py -> list)
    python teach_one.py --tests 8                # more test repetitions
    python teach_one.py --also twist_ccw swipe_right   # also test these afterwards (2 times each)
    python teach_one.py --keep                   # do NOT reset: teach on top of what the board knows since power-on
                                                 # (teaching a gesture it already knows re-teaches it)
Tip for twists: five examples of the same size and speed (about 0.9 s: flick and straight back), then test the same way.
Writes results/b1_teach_one_<time>.json and .log
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import data6dmg as D
import live_demo as LD
from b1_serial import Board

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEG = [1.2, 0.6, 25, 250, 500, 200, 400, 2000]
CFG = "CFG split=3 bits=4 policy=2 evict=1 steps=60 lr=0.0003 bnew=4 brep=12 aug=1 imprint=1 seed=1234 cap=0 margin=0.25"


def ask_info(b, r, tries=5):
    for _ in range(tries):
        r.drain(); b.send("INFO"); t0 = time.time()
        while time.time() - t0 < 3:
            m = r.get(3 - (time.time() - t0))
            if m and m[1].startswith("INFO"):
                try:
                    return json.loads(m[1][5:])
                except ValueError:
                    break
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gesture", default="twist_cw")
    ap.add_argument("--tests", type=int, default=5)
    ap.add_argument("--also", nargs="*", default=[], help="other gestures to test afterwards, 2 times each")
    ap.add_argument("--keep", action="store_true", help="keep what the board has learned since power-on")
    ap.add_argument("--port", default=None)
    a = ap.parse_args()
    cls = int(a.gesture) if a.gesture.isdigit() else D.GESTURES.index(a.gesture)
    name = D.GESTURES[cls]
    for g in a.also:
        if g not in D.GESTURES:
            raise SystemExit(f"unknown gesture {g}")

    RESULTS.mkdir(exist_ok=True)
    tag = time.strftime("%Y%m%d_%H%M%S")
    log = open(RESULTS / f"b1_teach_one_{tag}.log", "w")
    b = Board(a.port)
    r = LD.Reader(b, log)
    LD.banner(f"Teach one gesture on the Nano: {name}")
    b.send("LIVE 1"); time.sleep(0.2)
    info = ask_info(b, r)
    if info is None:
        raise SystemExit("  The board does not answer. Unplug and replug the USB cable, wait 5 s, run again.")
    print(f"  model {info['model']}  axis map {info['axis']}  gestures known now: {len(info.get('known', []))}")
    b.send("CANCEL"); time.sleep(0.2)
    if not a.keep:
        print("  resetting the board to the pre-trained model (conv3, 4-bit, lr 0.0003, margin 0.25)...")
        b.send(CFG); t0 = time.time()
        while time.time() - t0 < 60:
            m = r.get(60 - (time.time() - t0))
            if m and m[1].startswith("PLAN"):
                print(f"  reset done in {time.time() - t0:.1f} s"); break
    for _ in range(5):
        time.sleep(0.3); b.send("SEG " + " ".join(str(x) for x in SEG)); time.sleep(0.2); b.send("LIVE 1"); time.sleep(0.2)
        got = (ask_info(b, r) or {}).get("seg")
        if got and len(got) == len(SEG) and all(abs(float(x) - y) < 1e-3 for x, y in zip(got, SEG)):
            break
    else:
        raise SystemExit("  Could not set the segmentation thresholds on the board. Replug the USB cable and run again.")
    print("  Hold the board as always: flat, chips up, USB plug toward the wrist. Hold still before and after each gesture.")

    out = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), args=vars(a), info=info)
    t = LD.teach(r, b, cls)
    out["teach"] = t
    # durations of the five examples from the board log: uneven examples are the usual reason a gesture does not take
    log.flush()
    durs = [int(LD.kv(l).get("dur_ms", 0)) for l in open(log.name) if " TEACHING " in l][-5:]
    out["example_ms"] = durs
    if durs:
        spread = max(durs) / max(1, min(durs))
        print(f"  your five examples lasted {durs} ms" + ("  <- uneven (longest is %.1fx the shortest): try to make them alike" % spread if spread > 1.6 else "  (even)"))

    LD.banner(f"Test: {name} x {a.tests}")
    LD.wait_enter()
    rows = [LD.prompt_gesture(r, name, i + 1, a.tests) for i in range(a.tests)]
    out["test"] = rows
    ok = sum(1 for x in rows if x.get("correct"))
    others = []
    if a.also:
        LD.banner("Other gestures, 2 times each")
        LD.wait_enter()
        seq = [g for g in a.also for _ in range(2)]
        others = [LD.prompt_gesture(r, g, i + 1, len(seq)) for i, g in enumerate(seq)]
        out["also"] = others

    LD.banner("RESULT")
    loss = t.get("loss")
    print(f"  {name}: trained in {t.get('train_ms', 0) / 1000:.1f} s on the board, loss {loss} | test {ok}/{a.tests} correct")
    wrong = [x.get("pred", "missed") for x in rows if not x.get("correct")]
    if wrong:
        print("  wrong answers:", ", ".join(wrong))
    if others:
        print(f"  other gestures: {sum(1 for x in others if x.get('correct'))}/{len(others)} correct")
    (RESULTS / f"b1_teach_one_{tag}.json").write_text(json.dumps(out, indent=1))
    print(f"\n  saved results/b1_teach_one_{tag}.json")
    r.stop.set(); time.sleep(0.3); b.close(); log.close()


if __name__ == "__main__":
    main()
