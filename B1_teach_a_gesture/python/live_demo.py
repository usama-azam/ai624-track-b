"""Guided live demo of B1 (Week 1 + Week 2 milestones) with the real IMU.

Everything runs on the Nano (capture, segmentation, int8 inference, training, replay); this script only
tells the user which gesture to perform, sends TEACH <cls>, and scores what the board prints.

    python live_demo.py                  # teaches the two twists (the brief's demo)
    python live_demo.py --teach all      # teaches all six new gestures in the brief's order (~6 min more)
    python live_demo.py --reps 3         # repetitions per base gesture (default 2)
    python live_demo.py --teach-only --teach-base --teach all
                                         # first re-teach the original gestures with this Nano (5 examples each),
                                         # then teach the six new ones (~25 min in all)

Phases
  W1-a  still test           hold the board still: any detection is a false trigger
  W1-b  base gestures        pre-trained gestures: segmentation misses, extra triggers, live accuracy, latency
  W2-0  re-teach base        (--teach-base) the original gestures, 5 live examples each: they were learned from
                             Wii-remote recordings only, so the Nano's own examples close the sensor gap
  W2-a  teach on the device  5 examples each, board trains with latent replay (time per gesture, loss)
  W2-b  taught gestures      recognition of what was just taught
  W2-c  forgetting           the base gestures again after teaching
  W2-d  twist mirror         twist_cw vs twist_ccw confusion
Writes results/b1_live_demo_<time>.json and the raw board log results/b1_live_demo_<time>.log
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from pathlib import Path

import data6dmg as D
from b1_serial import Board

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"

# Cues match motion_guide/B1_motion_guide.html (6DMG medians): big, fast, whole-arm strokes, kit nose turning with it.
HOW = {
    "swipe_right": "FAST whole-arm sweep ~50 cm to the RIGHT (~0.7 s), nose turns right; stop and hold",
    "swipe_left": "FAST whole-arm sweep ~50 cm to the LEFT (~0.7 s), nose turns left; stop and hold",
    "swipe_up": "FAST sweep ~50 cm UP from belly to eye height, nose tips up; stop and hold",
    "swipe_down": "FAST sweep ~50 cm DOWN from eye to belly height, nose tips down; stop and hold",
    "swipe_upright": "FAST diagonal sweep ~50 cm UP and RIGHT; stop and hold",
    "swipe_upleft": "FAST diagonal sweep ~50 cm UP and LEFT; stop and hold",
    "swipe_downright": "FAST diagonal sweep ~50 cm DOWN and RIGHT; stop and hold",
    "swipe_downleft": "FAST diagonal sweep ~50 cm DOWN and LEFT; stop and hold",
    "poke_right": "jab ~30 cm RIGHT and straight back without pausing (~1 s total); hold",
    "poke_left": "jab ~30 cm LEFT and straight back without pausing (~1 s total); hold",
    "poke_up": "jab ~30 cm UP and straight back without pausing (~1 s total); hold",
    "poke_down": "jab ~30 cm DOWN and straight back without pausing (~1 s total); hold",
    "v_shape": "big V from top-left: down-right, then up-right, no stop at the bottom",
    "x_shape": "big X from top-left: down-right, up, down-left, no stops at the corners",
    "circle_hor_cw": "nose up; flat ~50 cm circle from the NEAR side: RIGHT, away, LEFT, back (~1.6 s)",
    "circle_hor_ccw": "nose up; flat ~50 cm circle from the NEAR side: LEFT, away, RIGHT, back (~1.6 s)",
    "circle_ver_cw": "~50 cm circle on a wall in front, from the TOP: right, down, left, up (~1.6 s)",
    "circle_ver_ccw": "~50 cm circle on a wall in front, from the TOP: left, down, right, up (~1.6 s)",
    "twist_cw": "arm still; sharp wrist flick ~100 deg CLOCKWISE and straight back (~0.9 s)",
    "twist_ccw": "arm still; sharp wrist flick ~110 deg ANTICLOCKWISE and straight back (~0.9 s)",
}
BASE_DEFAULT = ["swipe_right", "swipe_left", "swipe_up", "swipe_down",
                "poke_right", "poke_left", "poke_up", "poke_down", "v_shape", "x_shape"]


class Reader:
    """background reader: every board line goes to the log and to a queue"""

    def __init__(self, b: Board, log):
        self.b, self.log, self.q, self.stop = b, log, queue.Queue(), threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.stop.is_set():
            s = self.b.readline(0.2)
            if s:
                self.log.write(f"{time.time():.3f} {s}\n"); self.log.flush()
                self.q.put((time.time(), s))

    def drain(self):
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out

    def get(self, timeout):
        try:
            return self.q.get(timeout=max(0.01, timeout))
        except queue.Empty:
            return None


def kv(line: str) -> dict:
    return dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)


def banner(t):
    print("\n" + "=" * 72 + f"\n {t}\n" + "=" * 72)


def wait_enter(msg="Press Enter to start this part (hold the board, keep it still)..."):
    input(f"\n  {msg}")


def countdown():
    for s in ("3", "2", "1"):
        print(f"  {s}..", end="", flush=True); time.sleep(0.6)
    print("  GO!", flush=True)


def prompt_gesture(r: Reader, name: str, i: int, n: int, window=6.0) -> dict:
    """one prompted gesture: first G line = the result, more G lines = extra triggers"""
    print(f"\n  [{i}/{n}] {name.upper():16s} - {HOW[name]}")
    print("     (go back to the start now, then hold still)")
    # 2026-12-17: was 1.2 s and the queue was emptied BEFORE the countdown, so the hand returning to the start
    # (about 1 s + 250 ms end detection) was scored as the answer to the next prompt (40 detections for 28 prompts,
    # swipe + immediate return read as a poke). Now 2.5 s to return, and everything up to GO is discarded.
    time.sleep(2.5)
    countdown()
    pre = [s for _, s in r.drain() if s.startswith("G ")]     # anything detected before GO: return strokes, bumps
    end, res, extra, rej = time.time() + window, None, 0, 0
    while time.time() < end:
        m = r.get(end - time.time())
        if m is None:
            continue
        s = m[1]
        if s.startswith("G "):
            if res is None:
                res = kv(s); end = min(end, time.time() + 1.0)   # catch a split gesture right after
            else:
                extra += 1
        elif s.startswith("SEGREJECT"):
            rej += 1
    if res is None:
        print("     -> MISSED (no gesture detected)" + (f", {rej} rejected segment(s)" if rej else ""))
        return dict(target=name, missed=True, extra=extra, rejected=rej, idle_triggers=len(pre))
    ok = res.get("name") == name
    lat = int(res.get("t_end_to_label_us", 0)) / 1000
    print(f"     -> board says {res.get('name'):16s} p={res.get('p')}  {'CORRECT' if ok else 'wrong'}"
          f"   end->label {lat:.1f} ms (+{res.get('t_end_detect_ms')} ms end detection)"
          + (f"   +{extra} extra trigger(s)" if extra else ""))
    return dict(target=name, missed=False, pred=res.get("name"), p=float(res.get("p", 0)), correct=ok,
                end_to_label_ms=lat, dur_ms=int(res.get("dur_ms", 0)), t_inf_us=int(res.get("t_inf_us", 0)), t_pre_us=int(res.get("t_pre_us", 0)),
                extra=extra, rejected=rej, idle_triggers=len(pre))


def run_block(r, names, reps):
    seq = [g for _ in range(reps) for g in names]
    return [prompt_gesture(r, g, i + 1, len(seq)) for i, g in enumerate(seq)]


def score(rows):
    det = [x for x in rows if not x["missed"]]
    return dict(n=len(rows), missed=sum(x["missed"] for x in rows), extra_triggers=sum(x["extra"] for x in rows),
                idle_triggers=sum(x["idle_triggers"] for x in rows),
                correct=sum(x.get("correct", False) for x in rows),
                acc_of_all=round(sum(x.get("correct", False) for x in rows) / max(1, len(rows)), 3),
                mean_end_to_label_ms=round(sum(x["end_to_label_ms"] for x in det) / max(1, len(det)), 1),
                mean_infer_ms=round(sum(x["t_inf_us"] for x in det) / max(1, len(det)) / 1000, 1))


def teach(r: Reader, b: Board, cls: int) -> dict:
    name = D.GESTURES[cls]
    again = cls < D.N_BASE
    print(f"\n  {'RE-TEACH' if again else 'TEACH'} {name.upper()} (class {cls}) - {HOW[name]}")
    print("  Do it 5 times. After each one the board stops listening for ~2 s: go back to the start, hold still,")
    print("  and wait for GO.")
    print("  Use the speed and size you will use in the tests: the board learns the gesture as you show it.")
    wait_enter("Press Enter, then start performing it...")
    r.drain(); b.send(f"TEACH {cls}")
    t_start, got, rej = time.time(), 0, 0
    while True:
        m = r.get(240 - (time.time() - t_start))
        if m is None:
            print("  (no answer from the board for 4 min - cancelling)"); b.send("CANCEL")
            return dict(cls=cls, name=name, error="timeout")
        s = m[1]
        if s.startswith("TEACHMODE"):
            print("  board is in teaching mode -> GO (1 of 5)")
        elif s.startswith("TEACHING"):
            got += 1; k = kv(s)
            print(f"    example {k.get('example')} captured ({k.get('dur_ms')} ms)"
                  + ("" if got >= 5 else " -> return to the start SLOWLY and hold still (board is not listening)..."))
            if got >= 5:
                print("  training ON the board now (~37 s) - keep the board still...")
                t_tr = time.time()
        elif s.startswith("TEACHREADY"):
            print(f"    GO: example {got + 1} of 5")
        elif s.startswith("SEGREJECT"):
            rej += 1; k = kv(s)
            why = "too long" if "too long" in s else "too short"
            print(f"    ({why}: {k.get('dur_ms')} ms, not counted - do it again)")
        elif s.startswith("TRAINED"):
            k = kv(s)
            print(f"  TRAINED {name}: board time {float(k['total_ms']) / 1000:.1f} s "
                  f"(prefix {float(k['prefix_ms']) / 1000:.1f} s, fwd+bwd {float(k['fwd_bwd_ms']) / 1000:.1f} s), "
                  f"loss {k['loss']}, replay buffer {k['buffer']} entries")
            return dict(cls=cls, name=name, reteach=again, train_ms=float(k["total_ms"]), prefix_ms=float(k["prefix_ms"]),
                        fwd_bwd_ms=float(k["fwd_bwd_ms"]), update_ms=float(k["update_ms"]),
                        insert_ms=float(k["insert_ms"]), loss=float(k["loss"]), buffer=int(k["buffer"]),
                        rejected=rej, wall_s=round(time.time() - t_start, 1),
                        wait_after_5th_s=round(time.time() - t_tr, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--reps", type=int, default=2, help="repetitions per base gesture")
    ap.add_argument("--teach", default="twists", choices=["twists", "all"])
    ap.add_argument("--all-base", action="store_true", help="all 14 base gestures instead of 10")
    ap.add_argument("--teach-only", action="store_true",
                    help="skip the Week 1 part (still test, base gestures); start with teaching")
    ap.add_argument("--quick", action="store_true",
                    help="5-minute version for a timed presentation: 5 original gestures once (no still test), teach the "
                         "two twists, test each twice, the 5 originals again, twist mirror test 2 + 2")
    ap.add_argument("--teach-base", action="store_true",
                    help="first re-teach the base gestures with this Nano (5 examples each, ~1 min each)")
    a = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    tag = time.strftime("%Y%m%d_%H%M%S")
    log = open(RESULTS / f"b1_live_demo_{tag}.log", "w")
    b = Board(a.port)
    r = Reader(b, log)
    out = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), port=b.port, args=vars(a))
    base = D.GESTURES[:D.N_BASE] if a.all_base else BASE_DEFAULT
    n_test, n_mirror = 3, 3
    if a.quick:      # one of each kind of original: two swipes, two pokes, the V
        base, a.reps, a.teach, n_test, n_mirror = ["swipe_right", "swipe_up", "poke_left", "poke_down", "v_shape"], 1, "twists", 2, 2
    taught = [18, 19] if a.teach == "twists" else list(D.TAUGHT_ORDER)

    banner("B1 live demo - everything below runs on the Nano 33 BLE Sense")

    def ask_info(tries=5):
        """INFO with retries: on macOS the first command after opening the port, or one sent while the board is
        busy, is sometimes lost or loses characters (2026-12-17)."""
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

    b.send("LIVE 1"); time.sleep(0.2)
    info = ask_info()
    if info is None:
        raise SystemExit("  The board does not answer INFO. Unplug and replug the USB cable, wait 5 s, run again.")
    out["info"] = info
    print(f"  model {info['model']}  budget {info['budget']} B  split conv{info['split']}  "
          f"replay {info['bits']}-bit  IMU {info['imu_hz']:.0f} Hz  axis map {info['axis']}")
    print("  resetting the board to the pre-trained model with the deployed learner (conv3, 4-bit, lr 0.0003, margin 0.25)...")
    # CFG (not RESET): RESET keeps whatever configuration a previous device_protocol.py run left on the board
    b.send("CANCEL")                                   # leave any teaching mode a previous run left open
    b.send("CFG split=3 bits=4 policy=2 evict=1 steps=60 lr=0.0003 bnew=4 brep=12 aug=1 imprint=1 seed=1234 cap=0 margin=0.25")
    t0 = time.time()
    while time.time() - t0 < 60:                       # RESET re-plans memory and refills the replay buffer
        m = r.get(60 - (time.time() - t0))
        if m and m[1].startswith("PLAN"):
            print(f"  reset done in {time.time() - t0:.1f} s"); break
    # SEG only after the board has finished CFG, then read it back. 2026-12-17: sent while the board was busy with
    # CFG, the run that followed detected nothing at all (28 of 28 "missed", not even a rejected segment), which is
    # what a mangled threshold gives.
    want = [1.2, 0.6, 25, 250, 500, 200, 400, 2000]    # teaching: examples >= 400 ms, 2 s to return
    for attempt in range(5):
        time.sleep(0.3); b.send("SEG 1.2 0.6 25 250 500 200 400 2000"); time.sleep(0.2); b.send("LIVE 1"); time.sleep(0.2)
        info2 = ask_info()
        got = (info2 or {}).get("seg")
        if got and len(got) == len(want) and all(abs(float(x) - y) < 1e-3 for x, y in zip(got, want)):
            break
        print(f"  segmentation settings not confirmed (board says {got}), sending again...")
    else:
        raise SystemExit("  Could not set the segmentation thresholds on the board. Replug the USB cable and run again.")
    print(f"  segmentation on the board confirmed: {got}")
    time.sleep(0.5); r.drain()
    print("\n  Hold the board FLAT, components facing up, the same way as in the axis calibration.")
    print("  Before and after every gesture hold still for about 1 second.")

    progress = RESULTS / f"b1_live_demo_{tag}_progress.json"

    def save():   # after every part, so an interrupted demo is not lost
        progress.write_text(json.dumps(out, indent=1))

    still, s1 = [], None
    if not a.teach_only:
        if not a.quick:
            banner("WEEK 1 (a) - false-trigger test: hold the board STILL for 15 s")
            wait_enter()
            r.drain(); time.sleep(15)
            still = [s for _, s in r.drain() if s.startswith(("G ", "SEGREJECT"))]
            out["still_test"] = dict(seconds=15, detections=len(still), lines=still)
            print(f"  false triggers while still: {len(still)}")

        banner(f"WEEK 1 (b) - pre-trained base gestures ({len(base)} x {a.reps}): IMU match + segmentation")
        print("  After 3..2..1 GO, do the gesture once. The board's answer appears below.")
        wait_enter()
        out["base_before"] = run_block(r, base, a.reps)
        s1 = score(out["base_before"]); out["base_before_score"] = s1; save()
        print(f"\n  W1 result: {s1['n']} prompted, {s1['missed']} missed, {s1['extra_triggers']} extra triggers, "
              f"{s1['correct']} correct ({s1['acc_of_all']:.0%}), end->label {s1['mean_end_to_label_ms']} ms")

    out["teach"] = []
    if a.teach_base:
        banner(f"WEEK 2 (0) - re-teach the {len(base)} original gestures with this Nano (5 examples each)")
        print("  They were learned from Wii-remote recordings only. Teaching them here gives the board examples")
        print("  from its own sensor, so they compete fairly with the new gestures taught below.")
        for cls in [D.GESTURES.index(g) for g in base]:
            out["teach"].append(teach(r, b, cls)); save()
        banner("WEEK 2 (0b) - the original gestures right after re-teaching (1 each)")
        wait_enter()
        out["base_reteached"] = run_block(r, base, 1)
        s0 = score(out["base_reteached"]); out["base_reteached_score"] = s0; save()
        print(f"\n  original gestures after re-teaching: {s0['correct']}/{s0['n']} correct, {s0['missed']} missed")

    banner(f"WEEK 2 (a) - teach {len(taught)} new gesture(s) ON the device (5 examples each, latent replay)")
    for cls in taught:
        t = teach(r, b, cls); out["teach"].append(t)
        banner(f"WEEK 2 (b) - test the gesture just taught: {D.GESTURES[cls]} x {n_test}")
        wait_enter()
        t["test"] = run_block(r, [D.GESTURES[cls]], n_test)
        ts = score(t["test"]); save()
        print(f"\n  {D.GESTURES[cls]}: {ts['correct']}/{ts['n']} correct, {ts['missed']} missed")

    banner("WEEK 2 (c) - forgetting check: base gestures again after teaching (1 each)")
    wait_enter()
    out["base_after"] = run_block(r, base, 1)
    s2 = score(out["base_after"]); out["base_after_score"] = s2; save()

    if 18 in taught and 19 in taught:
        banner(f"WEEK 2 (d) - twist mirror test: twist_cw / twist_ccw alternating, {n_mirror} each")
        wait_enter()
        out["mirror"] = run_block(r, ["twist_cw", "twist_ccw"], n_mirror)

    r.drain(); b.send("MEM")
    t0 = time.time()
    while time.time() - t0 < 5:
        m = r.get(5 - (time.time() - t0))
        if m and m[1].startswith("MEM"):
            try:
                out["mem"] = Board.json_of(m[1])
            except Exception:  # noqa
                out["mem"] = m[1]
            break

    # ------------------------------------------------------------------ summary
    banner("SUMMARY")
    if s1:
        if "still_test" in out:
            print(f"  W1  still test: {len(still)} false trigger(s) in 15 s")
        print(f"  W1  base gestures: {s1['n']} prompted | missed {s1['missed']} | extra triggers {s1['extra_triggers']} | "
              f"correct {s1['correct']} ({s1['acc_of_all']:.0%})")
        print(f"      latency: inference {s1['mean_infer_ms']} ms, end-of-gesture -> label {s1['mean_end_to_label_ms']} ms "
              f"(+250 ms end detection)")
    if "base_reteached_score" in out:
        rt = [t for t in out["teach"] if t.get("reteach") and "train_ms" in t]
        s0 = out["base_reteached_score"]
        print(f"  W2  re-taught {len(rt)} original gestures, {sum(t['train_ms'] for t in rt) / 1000:.0f} s of training "
              f"on the board | right after: correct {s0['correct']}/{s0['n']} ({s0['acc_of_all']:.0%})")
    for t in out["teach"]:
        if "train_ms" in t and "test" in t:
            ts = score(t["test"])
            print(f"  W2  {t['name']:16s} trained in {t['train_ms'] / 1000:.1f} s on the board, loss {t['loss']:.3f} | "
                  f"live test {ts['correct']}/{ts['n']} correct")
    print(f"  W2  base gestures after teaching: correct {s2['correct']}/{s2['n']} ({s2['acc_of_all']:.0%})"
          + (f" vs before {s1['acc_of_all']:.0%}" if s1 else ""))
    if "mirror" in out:
        mm = [x for x in out["mirror"] if not x["missed"]]
        swap = sum(x["pred"] == ("twist_ccw" if x["target"] == "twist_cw" else "twist_cw") for x in mm)
        out["mirror_confusion"] = round(swap / max(1, len(mm)), 3)
        print(f"  W2  twist mirror confusion: {swap}/{len(mm)} detected twists got the mirror label")
    if isinstance(out.get("mem"), dict):
        mm = out["mem"]
        print(f"  SRAM: static {mm.get('data_bss')} B, heap peak {mm.get('heap_peak')} B, "
              f"stack peak {mm.get('main_stack_peak')} B, free {mm.get('free_now')} B")
    f = RESULTS / f"b1_live_demo_{tag}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"\n  saved {f}")
    r.stop.set(); time.sleep(0.3); b.close(); log.close()
    input("\n  Done. Press Enter to close.")


if __name__ == "__main__":
    main()
