"""Week 3: labelled gesture recordings from the Nano's own IMU, and offline scoring of any model on them.

Why: the 14 original gestures scored 3-4 / 14 live while recorded 6DMG visitors score 0.91. The only labelled
Nano recordings so far (results/b1_match_*.json, 36 attempts) were done at about a quarter of the 6DMG intensity
(results/b1_week3_gap.md). This script records a proper set and tells you, per gesture, how hard and how long you
moved compared with the dataset, and what each model would have answered.

    python nano_dataset.py record --person rafay --reps 5                 # all 20 gestures, 5 repetitions each
    python nano_dataset.py record --person rafay --only swipe_right poke_up --reps 10
    python nano_dataset.py eval   --model wide_qat wide_norm_qat          # every recording in data/nano/
    python nano_dataset.py import-match                                   # turn results/b1_match_*.json into a set
    python nano_dataset.py holds                                          # same recordings under other holds (axis maps)

record needs the B1 firmware on the board and a terminal you can type into (Enter = next, r = redo, q = stop).
The board only streams raw IMU samples (STREAM 1); mapping, bias and segmentation are redone here with the same
rules as imu_tick() in b1_gesture.ino, so a recording can be re-cut later with other thresholds.
Files: data/nano/<person>_<time>.npz (data/ is not in git; copy the files by hand to share them).
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np

import data6dmg as D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NANO = ROOT / "data" / "nano"
RESULTS = HERE.parent / "results"
DEG = 0.01745329252
ACC_CLAMP_G = 3.1
# 6DMG visitors, base gestures (python week3_gap_b1.py): what a dataset-like gesture looks like
REF_PEAK_ACC_G, REF_PEAK_GYRO = 1.06, 7.8
SEG_DEFAULT = dict(on=1.2, off=0.6, on_ms=25, off_ms=250, refr_ms=500, min_ms=200, pre=8)


def map_axes(raw: np.ndarray, axis, gbias) -> np.ndarray:
    """board frame [n,6] (acc g, gyro deg/s) -> 6DMG convention (acc g clamped, gyro rad/s), as in imu_tick()"""
    v = np.zeros((len(raw), 6), np.float32)
    for i in range(3):
        a = int(axis[i]); v[:, i] = np.clip(raw[:, abs(a) - 1] * (1 if a > 0 else -1), -ACC_CLAMP_G, ACC_CLAMP_G)
        g = int(axis[3 + i]); v[:, 3 + i] = (raw[:, 3 + abs(g) - 1] - gbias[abs(g) - 1]) * (1 if g > 0 else -1) * DEG
    return v


def fw_segment(v: np.ndarray, t_us: np.ndarray, on=1.2, off=0.6, on_ms=25, off_ms=250, refr_ms=500, min_ms=200, pre=8):
    """the firmware's motion-threshold segmentation on a mapped stream; returns [(start, end)] sample indices"""
    t = (t_us - t_us[0]) / 1000.0
    e = np.linalg.norm(v[:, 3:], axis=1) + 2.0 * np.abs(np.linalg.norm(v[:, :3], axis=1) - 1.0)
    segs, state, above, quiet, last_end, s, t0 = [], 0, None, None, -1e9, 0, 0
    for i in range(len(v)):
        if state == 0:
            if e[i] > on and (t[i] - last_end) >= refr_ms:
                above = i if above is None else above
            else:
                above = None
            if above is not None and (t[i] - t[above]) >= on_ms:
                s, t0, state, above, quiet = max(0, i - pre), above, 1, None, None
        else:
            if e[i] < off:
                quiet = i if quiet is None else quiet
            else:
                quiet = None
            if quiet is not None and (t[i] - t[quiet]) >= off_ms:
                if (t[quiet] - t[t0]) >= min_ms and quiet - s >= 8:
                    segs.append((s, quiet))
                state, last_end, quiet = 0, t[i], None
    return segs


def stats(seg: np.ndarray, dur_s: float) -> dict:
    return dict(dur_s=float(dur_s), peak_acc_g=float(np.abs(np.linalg.norm(seg[:, :3], axis=1) - 1.0).max()),
                peak_gyro=float(np.linalg.norm(seg[:, 3:], axis=1).max()))


def save(path: Path, recs: list[dict], meta: dict):
    lengths = np.array([len(r["raw"]) for r in recs], np.int32)
    np.savez_compressed(
        path, raw=np.concatenate([r["raw"] for r in recs], 0).astype(np.float32),
        t_us=np.concatenate([r["t_us"] for r in recs], 0).astype(np.float64), lengths=lengths,
        offsets=np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64),
        y=np.array([r["y"] for r in recs], np.int32), seg=np.array([r["seg"] for r in recs], np.int32),
        person=np.array([meta["person"]] * len(recs)), axis=np.array(meta["axis"], np.int32),
        gbias=np.array(meta["gbias"], np.float32), meta=json.dumps(meta))


def read_file(f, axis=None, window_default: float = 3.5) -> list[dict]:
    """recordings of one file as dict(y, person, file, raw [n,6] board frame, t_us, mapped, seg (s,e), found).
    Recordings made before the 2026-12-17 stale-sample fix span much more than the recording window (old samples
    from the serial buffer in front): only the last `window` seconds are the real recording, so those are cut to
    that and segmented again. `axis` overrides the axis map stored with the file."""
    z = np.load(f, allow_pickle=False)
    try:
        window = float(json.loads(str(z["meta"])).get("window_s", window_default))
    except Exception:
        window = window_default
    ax = list(axis) if axis is not None else z["axis"]
    out = []
    for i in range(len(z["y"])):
        o, n = int(z["offsets"][i]), int(z["lengths"][i])
        raw, t = z["raw"][o:o + n], z["t_us"][o:o + n]
        s, e = (int(x) for x in z["seg"][i])
        recut = (t[-1] - t[0]) / 1e6 > window + 0.5
        if recut:
            k = int(np.searchsorted(t, t[-1] - window * 1e6)); raw, t = raw[k:], t[k:]
        v = map_axes(raw, ax, z["gbias"])
        if recut:
            segs = fw_segment(v, t, **SEG_DEFAULT)
            s, e = max(segs, key=lambda p: p[1] - p[0]) if segs else (0, 0)
        found = e > s
        if not found:
            s, e = 0, len(v)
        out.append(dict(y=int(z["y"][i]), person=str(z["person"][i]), file=Path(f).name, found=bool(found), recut=bool(recut),
                        raw=raw, t_us=t, gbias=z["gbias"], axis=np.array(ax), seg=(s, e), mapped=v[s:e],
                        **stats(v[s:e], (t[e - 1] - t[s]) / 1e6)))
    return out


def load_sets(paths=None, axis=None) -> list[dict]:
    out = []
    for f in sorted(paths or glob.glob(str(NANO / "*.npz"))):
        out += read_file(f, axis)
    return out


def _load_sets_old(paths=None) -> list[dict]:
    """every recording as dict(y, person, seg [n,6] mapped + cropped, stats...)"""
    out = []
    for f in sorted(paths or glob.glob(str(NANO / "*.npz"))):
        z = np.load(f, allow_pickle=False)
        for i in range(len(z["y"])):
            o, n = int(z["offsets"][i]), int(z["lengths"][i])
            raw, t = z["raw"][o:o + n], z["t_us"][o:o + n]
            v = map_axes(raw, z["axis"], z["gbias"])
            s, e = (int(x) for x in z["seg"][i])
            found = e > s
            if not found:
                s, e = 0, n
            out.append(dict(y=int(z["y"][i]), person=str(z["person"][i]), file=Path(f).name, found=bool(found), mapped=v[s:e],
                            **stats(v[s:e], (t[e - 1] - t[s]) / 1e6)))
    return out


# ---------------------------------------------------------------------------------------------- record
def collect(board, seconds: float):
    """stream raw IMU samples for `seconds`, starting NOW.
    2026-12-17: the stream used to stay on while the script waited at a prompt. The samples piled up in the serial
    buffer and were read back as if they came after GO (segments longer than the window, "7 movements seen"), and the
    board blocked on a full USB buffer. Now the stream is switched on here, old bytes are dropped, and it is switched
    off again at the end."""
    board.send("STREAM 1"); time.sleep(0.12); board.ser.reset_input_buffer() if hasattr(board, "ser") else None
    try:
        return _collect(board, seconds)
    finally:
        try:
            board.send("STREAM 0"); time.sleep(0.05)
        except Exception:
            pass


def _collect(board, seconds: float):
    raw, tus = [], []
    end = time.time() + seconds
    while time.time() < end:
        s = board.readline(0.05)
        if s and s.startswith("I "):
            p = s.split()
            if len(p) == 8:
                try:
                    tus.append(float(p[1])); raw.append([float(x) for x in p[2:]])
                except ValueError:
                    pass
    return np.array(raw, np.float32).reshape(-1, 6), np.array(tus, np.float64)


def reconnect(port, wait_s: float = 60.0):
    """the USB link dropped (cable pulled or loose during a fast gesture): wait for the board and set it up again"""
    from b1_serial import Board
    print("\n   !! USB connection to the board was lost. Check the cable at both ends; waiting for the board ...")
    end = time.time() + wait_s
    while time.time() < end:
        time.sleep(1.5)
        try:
            b = Board(port)
            time.sleep(1.5)                      # the board restarts after a power loss
            b.ser.reset_input_buffer()
            b.send("STREAM 0"); time.sleep(0.3); b.ser.reset_input_buffer()
            b.cmd("LIVE 0", "OK", 5)
            print("   board is back. Hold still a moment, then repeat this gesture.\n")
            return b
        except Exception:
            pass
    raise SystemExit("board did not come back within a minute: replug the cable and run the script again (recordings so far are saved)")


def cmd_record(a, board=None, ask=input):
    if board is None:
        from b1_serial import Board
        board = Board(a.port)
    info = None
    for attempt in range(4):                   # the first INFO after a (re)connect is often lost while the board starts
        try:
            board.send("STREAM 0"); time.sleep(0.3); board.ser.reset_input_buffer()
            info = board.info(); break
        except TimeoutError:
            print("   board not answering yet, trying again ...")
            time.sleep(1.5)
    if info is None:
        raise SystemExit("\nThe board does not answer. Unplug the USB cable, plug it back in, wait 5 seconds and run this again.\n"
                         "If the orange LED next to the USB plug is slowly fading in and out, the reset button was pressed twice\n"
                         "(bootloader mode): unplugging and replugging gets it out. Keep your fingers off the small button on the board.")
    axis = info["axis"]
    names = a.only or D.GESTURES
    board.cmd("LIVE 0", "OK")
    print("Keep the board still for 2 s (gyro bias) ...")
    raw, _ = collect(board, 2.0)
    gbias = np.median(raw[:, 3:], 0)
    print("gyro bias deg/s", np.round(gbias, 2), " rest acc g", np.round(raw[:, :3].mean(0), 2), " samples/s %.0f" % (len(raw) / 2.0))
    meta = dict(person=a.person, time=time.strftime("%Y-%m-%d %H:%M:%S"), axis=list(axis), gbias=[float(x) for x in gbias],
                seg=SEG_DEFAULT, window_s=a.window, firmware_model=info.get("model"))
    recs, stop = [], False
    judge = None                               # the model on the board, run on the PC: says what it would answer
    try:
        import b1sim
        mp = HERE.parent / "models" / str(info.get("model")) / "model_blob.bin"
        if mp.exists():
            judge = b1sim.Learner(mp.read_bytes())
    except Exception as ex:
        print("   (no model feedback:", ex, ")")
    n_ok = 0
    NANO.mkdir(parents=True, exist_ok=True)
    out = NANO / f"{a.person}_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    print(f"\nDo each gesture big and fast, like the dataset: about {REF_PEAK_ACC_G:.1f} g of movement, 0.7-1.5 s,"
          " start from rest, stop at the end.\n")
    for name in names:
        g = D.GESTURES.index(name)
        k = 0
        while k < a.reps and not stop:
            ans = ask(f"[{name} {k + 1}/{a.reps}] Enter = record, q = stop: ").strip().lower()
            if ans == "q":
                stop = True; break
            try:
                print("   GO"); raw, tus = collect(board, a.window)
            except Exception as ex:            # serial.SerialException / OSError: the port vanished
                if "serial" not in type(ex).__module__ and not isinstance(ex, OSError):
                    raise
                try:
                    board.close()
                except Exception:
                    pass
                board = reconnect(a.port)
                continue
            if len(raw) < 20:
                print("   no samples from the board, try again"); continue
            if (tus[-1] - tus[0]) / 1e6 > a.window + 0.5:      # should not happen any more: stale samples
                keep_from = int(np.searchsorted(tus, tus[-1] - a.window * 1e6))
                raw, tus = raw[keep_from:], tus[keep_from:]
            v = map_axes(raw, axis, gbias)
            segs = fw_segment(v, tus, **{k2: v2 for k2, v2 in SEG_DEFAULT.items()})
            if not segs:
                print("   no movement found (too gentle for the board's motion threshold): again"); continue
            s, e = max(segs, key=lambda p: p[1] - p[0])
            st = stats(v[s:e], (tus[e - 1] - tus[s]) / 1e6)
            print("   %.2f s, movement %.2f g (%.0f %% of the dataset), rotation %.1f rad/s (%.0f %%)%s" % (
                st["dur_s"], st["peak_acc_g"], 100 * st["peak_acc_g"] / REF_PEAK_ACC_G, st["peak_gyro"],
                100 * st["peak_gyro"] / REF_PEAK_GYRO, "   [%d movements seen, longest kept]" % len(segs) if len(segs) > 1 else ""))
            if judge is not None and g < judge.n_base:
                pred = D.GESTURES[int(judge.predict_int8_batch(judge.preprocess(v[s:e])[None])[0])]
                print("   the model says: %s  %s" % (pred, "(right)" if pred == name else "(WRONG, wanted %s)" % name))
                hit = pred == name
            else:
                hit = False
            if not a.yes and ask("   keep? Enter = yes, r = redo: ").strip().lower().endswith("r"):   # stray keys typed during GO come first
                continue
            recs.append(dict(raw=raw, t_us=tus, y=g, seg=(s, e))); k += 1; n_ok += int(hit)
            save(out, recs, meta)              # after every recording, so nothing is lost if the link drops
        if stop:
            break
    try:
        board.send("STREAM 0"); board.send("LIVE 1")
    except Exception:
        pass
    if recs:
        save(out, recs, meta)
        print("saved", len(recs), "recordings ->", out)
        if judge is not None:
            print(f"model right on {n_ok} of {len(recs)} kept recordings")
        return out


# ---------------------------------------------------------------------------------------------- eval
def cmd_eval(a):
    import b1sim
    recs = load_sets(a.files or None, a.axis)
    if not recs:
        raise SystemExit(f"no recordings in {NANO} (run: python nano_dataset.py record ...  or  import-match)")
    y = np.array([r["y"] for r in recs]); found = np.array([r["found"] for r in recs])
    pa = np.array([r["peak_acc_g"] for r in recs]); pg = np.array([r["peak_gyro"] for r in recs]); du = np.array([r["dur_s"] for r in recs])
    lines = [f"# Nano recordings scored offline ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Files: {', '.join(sorted(set(r['file'] for r in recs)))}. Axis map: "
             f"{'as stored with each file' if a.axis is None else ' '.join(str(x) for x in a.axis)}. "
             f"{sum(r['recut'] for r in recs)} recordings were cut to their last 3.5 s (stale samples in front, see read_file).", "",
             f"{len(recs)} recordings from {sorted(set(r['person'] for r in recs))}; the board's motion threshold found a "
             f"movement in {int(found.sum())}. Median movement {np.median(pa):.2f} g "
             f"({100 * np.median(pa) / REF_PEAK_ACC_G:.0f} % of 6DMG's {REF_PEAK_ACC_G} g), rotation {np.median(pg):.1f} rad/s "
             f"({100 * np.median(pg) / REF_PEAK_GYRO:.0f} % of {REF_PEAK_GYRO}), duration {np.median(du):.2f} s.", "",
             "| model | all | movement found | base gestures | " + " | ".join(D.GESTURES[g] for g in sorted(set(y.tolist()))) + " |",
             "|---|---|---|---|" + "---|" * len(set(y.tolist()))]
    res = {}
    for m in a.model:
        L = b1sim.Learner((HERE.parent / "models" / m / "model_blob.bin").read_bytes())
        pred = L.predict_int8_batch(np.stack([L.preprocess(r["mapped"]) for r in recs]))
        ok = pred == y
        base = y < D.N_BASE
        res[m] = dict(acc=float(ok.mean()), acc_found=float(ok[found].mean()) if found.any() else None, n=len(y))
        lines.append(f"| {m} | {ok.mean():.2f} ({ok.sum()}/{len(y)}) | " + (f"{ok[found].mean():.2f} ({ok[found].sum()}/{found.sum()})" if found.any() else "-") +
                     " | " + (f"{ok[base].mean():.2f}" if base.any() else "-") + " | " +
                     " | ".join(f"{ok[y == g].sum()}/{(y == g).sum()}" for g in sorted(set(y.tolist()))) + " |")
    lines += ["", "Only the pre-trained int8 network is scored (the 14 base gestures; taught gestures need the board).",
              "Each recording is cut with the firmware's segmentation rule and goes through the firmware's preprocessing (host build)."]
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt + "\n"); print("\nwrote", a.out)
    return res


HOLDS = {"axis map of the recording": None, "kit turned 180": [-1, 3, -2, 3, -1, 2],
         "kit turned 90 left of the 11-21 calibration (board +x forward; USB toward the wrist in the 12-17 session)": [2, 3, -1, 3, 2, 1],
         "kit turned 90 right": [-2, 3, 1, 3, -2, -1], "2026-11-21 calibration (1 3 2 / 3 1 -2)": [1, 3, 2, 3, 1, -2]}


def cmd_holds(a):
    """score the same recordings under other ways of holding the kit (axis maps): finds a hold / map mismatch"""
    import b1sim
    raws = []
    for f in sorted(a.files or glob.glob(str(NANO / "*.npz"))):
        for r in read_file(f):
            s_, e_ = r["seg"]
            raws.append((r["y"], r["raw"][s_:e_], r["gbias"], r["axis"]))
    y = np.array([r[0] for r in raws])
    lines = [f"# Nano recordings scored under different holds ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"{len(raws)} recordings: " + ", ".join(Path(f).name for f in sorted(a.files or glob.glob(str(NANO / '*.npz')))), "",
             "| hold (axis map) | " + " | ".join(a.model) + " |", "|---|" + "---|" * len(a.model)]
    cols = {}
    for m in a.model:
        L = b1sim.Learner((HERE.parent / "models" / m / "model_blob.bin").read_bytes())   # one model loaded at a time
        for h, ax in HOLDS.items():
            p = L.predict_int8_batch(np.stack([L.preprocess(map_axes(r[1], ax if ax is not None else r[3], r[2])) for r in raws]))
            ok = p == y
            cols[(m, h)] = "%d/%d (swipes %d/%d, pokes V X %d/%d)" % (ok.sum(), len(y), ok[y < 8].sum(), (y < 8).sum(),
                                                                    ok[(y >= 8) & (y < 14)].sum(), ((y >= 8) & (y < 14)).sum())
    for h in HOLDS:
        lines.append(f"| {h} | " + " | ".join(cols[(m, h)] for m in a.model) + " |")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt + "\n"); print("\nwrote", a.out)


def cmd_import(a):
    """results/b1_match_*.json (2026-12-05, raw board samples + asked gesture) -> data/nano/match20261205_*.npz"""
    NANO.mkdir(parents=True, exist_ok=True)
    for f in sorted(glob.glob(str(RESULTS / "b1_match_*.json"))):
        J = json.loads(Path(f).read_text())
        hz = J.get("stream_hz", 99.0)
        recs = []
        for at in J["attempts"]:
            raw = np.array(at["raw"], np.float32)
            tus = np.arange(len(raw)) * (1e6 / hz)
            segs = fw_segment(map_axes(raw, J["map"], J["gyro_bias"]), tus, **SEG_DEFAULT)
            recs.append(dict(raw=raw, t_us=tus, y=D.GESTURES.index(at["gesture"]), seg=max(segs, key=lambda p: p[1] - p[0]) if segs else (0, 0)))
        out = NANO / ("match" + Path(f).stem.replace("b1_match_", "") + ".npz")
        save(out, recs, dict(person="match20261205", time=J["time"], axis=J["map"], gbias=J["gyro_bias"], seg=SEG_DEFAULT, source=Path(f).name))
        print("wrote", out, len(recs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record"); r.add_argument("--person", required=True); r.add_argument("--reps", type=int, default=5)
    r.add_argument("--only", nargs="*", choices=D.GESTURES); r.add_argument("--window", type=float, default=3.5, help="seconds recorded after GO")
    r.add_argument("--port", default=None); r.add_argument("--yes", action="store_true", help="keep every recording without asking")
    e = sub.add_parser("eval"); e.add_argument("--model", nargs="+", default=["wide_qat", "wide_norm_qat"])
    e.add_argument("--axis", nargs=6, type=int, default=None, help="score with this axis map, not the one stored with each file")
    e.add_argument("--files", nargs="*"); e.add_argument("--out", default="")
    sub.add_parser("import-match")
    h = sub.add_parser("holds"); h.add_argument("--model", nargs="+", default=["wide_qat", "wide_norm_qat"])
    h.add_argument("--files", nargs="*"); h.add_argument("--out", default="")
    a = ap.parse_args()
    {"record": cmd_record, "eval": cmd_eval, "import-match": cmd_import, "holds": cmd_holds}[a.cmd](a)


if __name__ == "__main__":
    main()
