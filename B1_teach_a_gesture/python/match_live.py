"""Live: do each base gesture, compare YOUR sensor readings with the 6DMG dataset's readings for it.

For every attempt the raw board IMU is mapped into the 6DMG axes (the map on the board, plus the three other
ways the kit could be turned on the table), cut to the motion, and scored against the dataset template
(correlation of the 6 signals, 0..1; dataset visitors score median 0.79, 25th percentile 0.69):
  - match score with the gesture you were asked for, and which of the 14 your motion resembles most
  - which signals agree in direction with the dataset (acc right/up/back, yaw, pitch, roll)
  - what the board's model recognised at the same time
  - whether the kit turned by 90/180 deg would match much better (= a mapping/hold problem)

    python match_live.py                 # all 14 base gestures, one attempt each, summary, then it closes
    python match_live.py --interactive   # pause after each result: Enter next / r retry / q finish
    python match_live.py --only swipe_up swipe_down
Templates: python build_templates.py (models/b1_templates.npz). Writes results/b1_match_<time>.json
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np

from b1_serial import Board
from build_templates import score, segment

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
TP = np.load(HERE.parent / "models" / "b1_templates.npz")
TPL, SCALE, NAMES = TP["tpl"], TP["scale"], [str(n) for n in TP["names"]]
MED_DUR, MED_PEAK = TP["med_dur"], TP["med_peak"]
HOW = {
    "swipe_right": "FAST sweep ~50 cm RIGHT (~0.6 s), far edge turning a little right (like a TV pointer)",
    "swipe_left": "FAST sweep ~45 cm LEFT (~0.6 s), far edge turning a little left",
    "swipe_up": "FAST rise ~35 cm (~0.6 s) while tipping the far edge UP (~50 deg); stop tipped up",
    "swipe_down": "FAST drop ~40 cm (~0.6 s) while tipping the far edge DOWN (~50 deg); stop tipped down",
    "swipe_upright": "diagonal sweep UP and RIGHT, ~30 cm each way",
    "swipe_upleft": "diagonal sweep UP and LEFT",
    "swipe_downright": "diagonal sweep DOWN and RIGHT",
    "swipe_downleft": "diagonal sweep DOWN and LEFT",
    "poke_right": "jab ~40 cm RIGHT and come straight back",
    "poke_left": "jab ~40 cm LEFT and come straight back",
    "poke_up": "jab ~45 cm UP and come straight back down",
    "poke_down": "jab ~45 cm DOWN and come straight back up",
    "v_shape": "draw a V: down-right, then up-right",
    "x_shape": "draw an X: one diagonal, back, then the other diagonal",
}
CH = ["acc right", "acc up", "acc back", "yaw (turn L/R)", "pitch (tip up/dn)", "roll (twist)"]


def reader(b, q, stop, log):
    while not stop.is_set():
        s = b.readline(0.2)
        if s:
            log.write(f"{time.time():.3f} {s}\n"); log.flush(); q.put(s)


def drain(q):
    out = []
    while True:
        try:
            out.append(q.get_nowait())
        except queue.Empty:
            return out


def collect(q, sec):
    end, imu, preds = time.time() + sec, [], []
    while time.time() < end:
        try:
            s = q.get(timeout=0.05)
        except queue.Empty:
            continue
        if s.startswith("I "):
            p = s.split()
            if len(p) == 8:
                imu.append([float(v) for v in p[1:8]])
        elif s.startswith("G "):
            preds.append(dict(x.split("=", 1) for x in s.split()[1:] if "=" in x))
    return np.array(imu), preds


def capture(q, rest_acc, bias, fs, wait=6.0, pre=0.3, quiet=0.4, maxlen=3.5):
    """motion-triggered recording. Tilt-independent: uses |acc| - 1 g (linear acceleration) and gyro speed, so
    holding the kit at a slightly different angle is not 'motion'. Waits until the kit is still for 0.5 s, prints GO,
    waits for the onset, keeps `pre` s before it, stops after `quiet` s of stillness or `maxlen` s; board
    predictions are collected for 0.8 s more. Returns raw [n,6], predictions, seconds from GO to the onset (None)."""
    g0 = float(np.linalg.norm(rest_acc))
    buf, preds = [], []
    n_still = n_hi = 0; start = None; go = None; warned = False; t_arm = time.time()
    npre, nq, nmax = int(pre * fs), int(quiet * fs), int(maxlen * fs)
    while True:
        if go is not None and start is None and time.time() - go > wait:
            return np.array(buf[-npre:]), preds, None
        try:
            s = q.get(timeout=0.05)
        except queue.Empty:
            continue
        if s.startswith("G "):
            if go is not None:
                preds.append(dict(x.split("=", 1) for x in s.split()[1:] if "=" in x))
            continue
        p = s.split()
        if not s.startswith("I ") or len(p) != 8:
            continue
        v = [float(x) for x in p[2:8]]
        buf.append(v)
        lin = abs(float(np.linalg.norm(v[:3])) - g0)
        rot = float(np.linalg.norm(np.array(v[3:]) - bias))
        quiet_now = lin < 0.06 and rot < 15
        n_still = n_still + 1 if quiet_now else 0
        if go is None:                                   # phase 0: wait for a still kit, then GO
            if n_still >= int(0.5 * fs):
                go = time.time(); buf = buf[-npre:]; n_still = 0
                print("  GO!", flush=True)
            elif not warned and time.time() - t_arm > 1.5:
                print("  (hold the kit still ...)", end="", flush=True); warned = True
            continue
        if start is None:                                # phase 1: wait for the onset
            n_hi = n_hi + 1 if (lin > 0.15 or rot > 40) else 0
            if n_hi >= 3:
                start = max(0, len(buf) - 3 - npre); on = time.time() - go - 3 / fs; n_still = 0
            continue
        if (n_still >= nq and len(buf) - start > npre + int(0.3 * fs)) or len(buf) - start >= nmax + npre:
            break                                        # phase 2: still again (or too long)
    end = time.time() + 0.8                              # the board labels a gesture shortly after it ends
    while time.time() < end:
        try:
            s = q.get(timeout=0.05)
        except queue.Empty:
            continue
        if s.startswith("G "):
            preds.append(dict(x.split("=", 1) for x in s.split()[1:] if "=" in x))
    return np.array(buf[start:]), preds, on


def apply_map(raw, amap, bias):
    """raw [n,6] board acc (g) + gyro (deg/s) -> 6DMG acc (g) + gyro (rad/s); same as the firmware"""
    out = np.zeros_like(raw)
    for i in range(3):
        a, g = amap[i], amap[3 + i]
        out[:, i] = raw[:, abs(a) - 1] * np.sign(a)
        out[:, 3 + i] = (raw[:, 3 + abs(g) - 1] - bias[abs(g) - 1]) * np.sign(g) * np.pi / 180
    return out


def holds(rest_acc, cur):
    """the current map plus the kit turned 90/180/270 deg about the vertical (up from gravity)"""
    ui = int(np.argmax(np.abs(rest_acc))); us = int(np.sign(rest_acc[ui]))
    e_up = np.zeros(3); e_up[ui] = us
    cands = {}
    for k in range(3):
        if k == ui:
            continue
        for s in (1, -1):
            e_r = np.zeros(3); e_r[k] = s
            e_b = np.cross(e_up, e_r); bi = int(np.argmax(np.abs(e_b))); bs = int(np.sign(e_b[bi]))
            cands[(k, s)] = [s * (k + 1), us * (ui + 1), bs * (bi + 1), us * (ui + 1), s * (k + 1), -bs * (bi + 1)]
    cur_r = (abs(cur[0]) - 1, int(np.sign(cur[0])))
    named = {"as on the board": list(cur)}
    ang = {}
    for key, m in cands.items():
        if m == list(cur):
            continue
        r0 = np.zeros(3); r0[cur_r[0]] = cur_r[1]; r1 = np.zeros(3); r1[key[0]] = key[1]
        a = np.degrees(np.arctan2(np.cross(r0, r1) @ e_up, r0 @ r1))
        ang[key] = a
        named[{180: "kit turned 180", -180: "kit turned 180", 90: "kit turned 90 left", -90: "kit turned 90 right"}
              .get(int(round(a)), f"turned {a:.0f}")] = m
    return named


def signs(seg):
    """direction summary: acc first-half minus second-half (lobe), gyro mean"""
    h = len(seg) // 2
    return np.concatenate([seg[:h, :3].mean(0) - seg[h:, :3].mean(0), seg[:, 3:].mean(0)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--interactive", action="store_true")
    a = ap.parse_args()
    todo = a.only or NAMES
    RESULTS.mkdir(exist_ok=True)
    tag = time.strftime("%Y%m%d_%H%M%S")
    log = open(RESULTS / f"b1_match_{tag}.log", "w")
    b = Board(a.port)
    q, stop = queue.Queue(), threading.Event()
    threading.Thread(target=reader, args=(b, q, stop, log), daemon=True).start()
    b.send("STREAM 0"); b.send("LIVE 1"); b.send("INFO"); time.sleep(1.0)
    info = next((json.loads(s[5:]) for s in drain(q) if s.startswith("INFO")), {})
    cur = info.get("axis", [1, 3, 2, 3, 1, -2])
    print(f"\n  map on the board: AXIS {' '.join(map(str, cur))}   -- resetting the board to the pre-trained model...")
    b.send("RESET"); t0 = time.time()
    while time.time() - t0 < 60 and not any(s.startswith("PLAN") for s in drain(q)):
        time.sleep(0.2)
    b.send("STREAM 1")
    print("\n  Hold the kit: chips up, USB cable toward your wrist, far edge pointing ahead (see the hold guide).")
    input("  Press Enter and keep it STILL for 2 s ...")
    drain(q); rest, _ = collect(q, 2.0)
    rest_acc, bias = rest[:, 1:4].mean(0), rest[:, 4:7].mean(0)
    fs = 1e6 / float(np.median(np.diff(rest[:, 0])))       # IMU stream rate (~104 Hz while streaming)
    H = holds(rest_acc, cur)
    print(f"  ok: gravity {np.round(rest_acc, 2)} g, gyro offset {np.round(bias, 1)} deg/s, {fs:.0f} samples/s")
    print("\n  For each gesture: start right after GO (recording starts when you move), do it ONCE,")
    print("  then hold STILL at the end until the result prints.")
    print("  Do it FAST like the dataset users: swipes ~0.6 s, pokes ~0.9 s out and back.")
    print("  Then bring the kit back SLOWLY." + ("  Keys after a result: Enter = next, r = retry, q = finish."
          if a.interactive else "  The next gesture starts by itself 4 s after each result."))
    if not a.interactive:
        input("  Press Enter to start the 14 gestures ...")

    res, gi = [], 0
    while gi < len(todo):
        g = todo[gi]; t = NAMES.index(g)
        print(f"\n  ----- [{gi + 1}/{len(todo)}] {g.upper()}: {HOW[g]}")
        time.sleep(0.8); drain(q)
        for c in "321":
            print(f"  {c}..", end="", flush=True); time.sleep(0.5)
        drain(q)                                           # drop the samples from the countdown
        raw, preds, onset = capture(q, rest_acc, bias, fs)
        if onset is None:
            print("  (no movement in 6 s - again)"); continue
        if len(raw) < 0.3 * fs:
            print("  (too short - again)"); continue
        out = {}
        for hn, m in H.items():
            seg = segment(apply_map(raw, m, bias))
            sc = np.array([score(seg, TPL[k], SCALE) for k in range(len(NAMES))])
            out[hn] = dict(seg=seg, sc=sc)
        me = out["as on the board"]; sc = me["sc"]
        _, n_mot, peak = segment(apply_map(raw, H["as on the board"], bias), info=True)
        dur = n_mot / fs
        best = int(sc.argmax()); own = float(sc[t])
        alt = max(((hn, float(o["sc"][t])) for hn, o in out.items() if hn != "as on the board"), key=lambda x: x[1])
        board = preds[0].get("name") if preds else "(nothing)"
        top2 = t in np.argsort(-sc)[:2]
        verdict = "MATCH" if own >= 0.6 and top2 else ("CLOSE" if own >= 0.45 else "NO MATCH")
        print(f"  your readings vs dataset '{g}': score {own:.2f}  -> {verdict}"
              f"   (dataset users: median 0.79)")
        top = np.argsort(-sc)[:3]
        print("  most similar dataset gestures: " + ", ".join(f"{NAMES[k]} {sc[k]:.2f}" for k in top))
        print(f"  board's model recognised: {board}")
        print(f"  speed: you {dur:.2f} s, peak {peak:.2f} g   | dataset {MED_DUR[t]:.2f} s, peak {MED_PEAK[t]:.2f} g"
              + ("   -> do it FASTER / snappier" if peak < 0.5 * MED_PEAK[t] else ""))
        ts, us = signs(TPL[t]), signs(me["seg"])
        lim = np.r_[np.full(3, np.abs(ts[:3]).max()), np.full(3, np.abs(ts[3:]).max())]
        print("     signal              dataset    you     direction")
        bad = []
        for k in range(6):
            if abs(ts[k]) >= 0.35 * lim[k]:
                ok = np.sign(ts[k]) == np.sign(us[k]) and abs(us[k]) > 0.15 * abs(ts[k])
                bad += [] if ok else [CH[k]]
                print(f"     {CH[k]:18s} {ts[k]:+7.2f}  {us[k]:+7.2f}    {'same' if ok else 'OPPOSITE/missing'}")
        if alt[1] > own + 0.2:
            print(f"  !! with the {alt[0]} your motion would score {alt[1]:.2f} - looks like a hold/mapping problem")
        elif bad:
            print("  hint: fix the direction of: " + ", ".join(bad))
        res.append(dict(gesture=g, score=own, verdict=verdict, best=NAMES[best], board=board,
                        dur_s=float(dur), peak_g=float(peak), wrong_dir=bad, start_after_go_s=float(onset),
                        top3=[[NAMES[k], float(sc[k])] for k in top],
                        holds={hn: float(o["sc"][t]) for hn, o in out.items()}, raw=raw.round(4).tolist()))
        if not a.interactive:
            gi += 1
            if gi < len(todo):
                print("  next gesture in 4 s - bring the kit back SLOWLY to the start position"); time.sleep(4)
            continue
        k = input("  [Enter] next / r retry / q finish: ").strip().lower()
        if k == "q":
            break
        if k != "r":
            gi += 1
    b.send("STREAM 0"); time.sleep(0.3)

    # ------------------------------------------------------------ summary (last attempt per gesture)
    last = {r["gesture"]: r for r in res}
    print("\n" + "=" * 74 + "\n  SUMMARY (last attempt of each gesture)\n" + "=" * 74)
    print(f"  {'gesture':16s} {'score':>5s}  {'verdict':9s} {'most like':16s} {'board said':16s} peak you/dataset")
    for g, r in last.items():
        print(f"  {g:16s} {r['score']:5.2f}  {r['verdict']:9s} {r['best']:16s} {str(r['board']):16s} "
              f"{r['peak_g']:.1f} / {MED_PEAK[NAMES.index(g)]:.1f} g")
    n_ok = sum(r["verdict"] == "MATCH" for r in last.values())
    print(f"\n  {n_ok}/{len(last)} gestures match the dataset")
    if last:
        avg = {hn: float(np.mean([r["holds"][hn] for r in last.values()])) for hn in H}
        print("  average score by hold: " + ", ".join(f"{hn} {v:.2f}" for hn, v in avg.items()))
        bh = max(avg, key=avg.get)
        if bh != "as on the board" and avg[bh] > avg["as on the board"] + 0.1:
            m = H[bh]
            print(f"  -> the motions fit the dataset better with '{bh}': AXIS {' '.join(map(str, m))}")
            if a.interactive and input("  send this map to the board now? (y/n): ").strip().lower() == "y":
                b.send("AXIS " + " ".join(map(str, m))); time.sleep(0.5); print("  sent (until power-off / re-upload)")
        else:
            print("  -> the map on the board fits your motions best")
    f = RESULTS / f"b1_match_{tag}.json"
    f.write_text(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), map=cur, holds=H,
                                 rest_acc=rest_acc.tolist(), gyro_bias=bias.tolist(), stream_hz=fs, attempts=res), indent=0))
    print(f"  saved {f}")
    stop.set(); time.sleep(0.3); b.close(); log.close()
    if a.interactive:
        input("\n  Press Enter to close.")
    else:
        print("\n  Done - closing in 5 s."); time.sleep(5)


if __name__ == "__main__":
    main()
