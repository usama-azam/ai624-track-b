"""B1 live demo driven from the 3D motion guide.

This script owns the board's USB port and serves the 3D guide on http://127.0.0.1:8765 with a live panel. The page
shows each gesture, counts you in (3-2-1) and plays the animation; you do the gesture with it; this script reads the
board's answer and sends it back to the page. Every step is also printed here, and the results are saved like
live_demo.py: results/b1_live_web_<time>.json and the raw board log results/b1_live_web_<time>.log.

    python live_web.py                 (then open http://127.0.0.1:8765 if it does not open by itself)
    python live_web.py --no-browser --port COM4
Close the Arduino Serial Monitor first. Stop with Ctrl-C.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import data6dmg as D
from b1_serial import Board
from live_demo import Reader, kv, score

HERE = Path(__file__).resolve().parent
GUIDE = HERE.parent / "motion_guide"
RESULTS = HERE.parent / "results"
DEPLOYED_CFG = "CFG split=3 bits=4 policy=2 evict=1 steps=60 lr=0.0003 bnew=4 brep=12 aug=1 imprint=1 seed=1234 cap=0 margin=0.25"
SEG = "SEG 1.2 0.6 25 250 500 200"


def say(msg: str):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class Session:
    def __init__(self, b: Board, r: Reader, tag: str):
        self.b, self.r, self.tag = b, r, tag
        self.lock = threading.Lock()
        self.out = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), port=b.port, driver="live_web.py (3D guide)",
                        trials={}, teach=[])
        self.teach_cur = None
        self.abort = threading.Event()

    def get(self, timeout):
        """next board line, or None after timeout or when a reset was requested"""
        end = time.time() + timeout
        while time.time() < end and not self.abort.is_set():
            m = self.r.get(min(0.25, end - time.time()))
            if m:
                return m
        return None

    # ---- helpers
    def wait(self, prefixes, timeout):
        end = time.time() + timeout
        while time.time() < end and not self.abort.is_set():
            m = self.get(end - time.time())
            if m and m[1].startswith(prefixes):
                return m[1]
        return None

    # ---- API steps
    def info(self, _):
        self.r.drain(); self.b.send("INFO")
        s = self.wait(("INFO",), 5)
        info = json.loads(s[5:]) if s else {}
        self.out["info"] = info
        return dict(ok=bool(s), info=info)

    def reset(self, _):
        say("resetting the board: pre-trained model, deployed learner (conv3, 4-bit, lr 0.0003) ...")
        self.r.drain(); self.b.send("CANCEL"); self.b.send("LIVE 1"); self.b.send(DEPLOYED_CFG); self.b.send(SEG)
        t0 = time.time(); s = self.wait(("PLAN",), 90)
        plan = Board.json_of(s) if s else None
        self.out["plan"] = plan
        say(f"reset done in {time.time() - t0:.1f} s, replay capacity {plan and plan.get('capacity')}")
        time.sleep(0.5); self.r.drain()
        return dict(ok=bool(s), plan=plan, seconds=round(time.time() - t0, 1))

    def still(self, a):
        sec = float(a.get("seconds", 15))
        say(f"still test: {sec:.0f} s, hold the board still")
        self.r.drain(); t_end = time.time() + sec
        while time.time() < t_end and not self.abort.is_set():
            time.sleep(0.2)
        hits = [s for _, s in self.r.drain() if s.startswith(("G ", "SEGREJECT"))]
        self.out["still_test"] = dict(seconds=sec, detections=len(hits), lines=hits)
        say(f"  false triggers while still: {len(hits)}")
        return dict(detections=len(hits), lines=hits)

    def trial(self, a):
        name, phase, window = a["name"], a.get("phase", "trials"), float(a.get("window", 8))
        idle = [s for _, s in self.r.drain() if s.startswith("G ")]   # detections nobody asked for
        end, res, extra, rej, t0 = time.time() + window, None, 0, 0, time.time()
        while time.time() < end and not self.abort.is_set():
            m = self.get(end - time.time())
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
            row = dict(target=name, missed=True, extra=extra, rejected=rej, idle_triggers=len(idle))
            say(f"  [{phase}] {name:16s} -> MISSED" + (f" ({rej} rejected segment)" if rej else ""))
        else:
            ok = res.get("name") == name
            row = dict(target=name, missed=False, pred=res.get("name"), p=float(res.get("p", 0)), correct=ok,
                       end_to_label_ms=int(res.get("t_end_to_label_us", 0)) / 1000, dur_ms=int(res.get("dur_ms", 0)),
                       t_inf_us=int(res.get("t_inf_us", 0)), t_pre_us=int(res.get("t_pre_us", 0)),
                       extra=extra, rejected=rej, idle_triggers=len(idle), t_detect_s=round(time.time() - t0, 2))
            say(f"  [{phase}] {name:16s} -> board says {row['pred']:16s} p={row['p']:.2f} "
                f"{'CORRECT' if ok else 'wrong'}  ({row['dur_ms']} ms gesture)" + (f" +{extra} extra" if extra else ""))
        self.out["trials"].setdefault(phase, []).append(row)
        self.autosave()
        return row

    def undo(self, a):
        rows = self.out["trials"].get(a.get("phase", "trials"), [])
        if rows:
            rows.pop(); say(f"  [{a.get('phase')}] last result removed (redo)")
        return dict(ok=True, n=len(rows))

    def teach_start(self, a):
        cls = int(a["cls"]); name = D.GESTURES[cls]
        say(f"TEACH {name} (class {cls}): 5 examples, then the board trains")
        self.r.drain(); self.b.send(f"TEACH {cls}")
        ok = self.wait(("TEACHMODE",), 5) is not None
        self.teach_cur = dict(cls=cls, name=name, examples=[], rejected=0, t_start=time.time())
        return dict(ok=ok, name=name)

    def teach_example(self, a):
        window = float(a.get("window", 9)); end = time.time() + window
        while time.time() < end and not self.abort.is_set():
            m = self.get(end - time.time())
            if m is None:
                continue
            s = m[1]
            if s.startswith("TEACHING"):
                k = kv(s); self.teach_cur["examples"].append(k)
                say(f"    example {k.get('example')}/5 captured ({k.get('dur_ms', '?')} ms)")
                return dict(ok=True, example=int(k.get("example", 0)), dur_ms=k.get("dur_ms"), len=k.get("len"))
            if s.startswith("SEGREJECT"):
                self.teach_cur["rejected"] += 1
                say("    rejected (too short or too long) - do it again")
                return dict(ok=False, why="rejected: too short or too long")
        say("    nothing detected - do it again")
        return dict(ok=False, why="nothing detected")

    def teach_train(self, _):
        t0 = time.time(); say("    training on the board (~37 s) ...")
        s = self.wait(("TRAINED",), 240)
        t = self.teach_cur
        if not s:
            self.b.send("CANCEL"); t["error"] = "timeout"; self.out["teach"].append(t)
            return dict(ok=False)
        k = kv(s)
        t.update(train_ms=float(k["total_ms"]), prefix_ms=float(k["prefix_ms"]), fwd_bwd_ms=float(k["fwd_bwd_ms"]),
                 loss=float(k["loss"]), buffer=int(k["buffer"]), wall_s=round(time.time() - t["t_start"], 1),
                 wait_after_5th_s=round(time.time() - t0, 1))
        t.pop("t_start", None); self.out["teach"].append(t); self.autosave()
        say(f"  TRAINED {t['name']}: {t['train_ms'] / 1000:.1f} s on the board, loss {t['loss']:.3f}, buffer {t['buffer']}")
        return dict(ok=True, **{k2: t[k2] for k2 in ("name", "train_ms", "loss", "buffer")})

    def autosave(self):
        """progress file after every step, so an interrupted session is not lost"""
        (RESULTS / f"b1_live_web_{self.tag}_progress.json").write_text(json.dumps(self.out, indent=1))

    def restart(self, _):
        """Reset button: keep what was done so far (saved as _partial), then a fresh session and a fresh board."""
        say("RESET requested from the page")
        if self.out["trials"] or self.out["teach"]:
            f = RESULTS / f"b1_live_web_{self.tag}_partial.json"
            f.write_text(json.dumps(self.out, indent=1)); say(f"  partial results saved: {f.name}")
        self.b.send("CANCEL")
        self.tag = time.strftime("%Y%m%d_%H%M%S")
        self.out = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), port=self.b.port, driver="live_web.py (3D guide)",
                        trials={}, teach=[])
        self.teach_cur = None
        return self.reset({})

    def cancel(self, _):
        self.b.send("CANCEL"); return dict(ok=True)

    def save(self, _):
        self.r.drain(); self.b.send("MEM")
        s = self.wait(("MEM",), 5)
        if s:
            self.out["mem"] = Board.json_of(s)
        tr = self.out["trials"]
        summ = {ph: score(rows) for ph, rows in tr.items() if rows}
        mm = [x for x in tr.get("mirror", []) if not x["missed"]]
        if mm:
            swap = sum(x["pred"] == ("twist_ccw" if x["target"] == "twist_cw" else "twist_cw") for x in mm)
            summ["mirror_confusion"] = round(swap / len(mm), 3)
        per = {}
        for ph in ("taught_test",):
            for x in tr.get(ph, []):
                d = per.setdefault(x["target"], [0, 0]); d[0] += bool(x.get("correct")); d[1] += 1
        summ["taught_per_gesture"] = {k: f"{c}/{n}" for k, (c, n) in per.items()}
        self.out["summary"] = summ
        f = RESULTS / f"b1_live_web_{self.tag}.json"
        f.write_text(json.dumps(self.out, indent=1))
        say("SUMMARY " + json.dumps(summ))
        say(f"saved {f}")
        return dict(ok=True, file=f.name, summary=summ, still=self.out.get("still_test", {}).get("detections"),
                    teach=[{k: t.get(k) for k in ("name", "train_ms", "loss")} for t in self.out["teach"]])


def make_handler(sess: Session):
    routes = {n: getattr(sess, n) for n in ("info", "reset", "restart", "still", "trial", "undo", "teach_start", "teach_example",
                                             "teach_train", "cancel", "save")}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype):
            self.send_response(code); self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html") or self.path.startswith("/#"):
                html = (GUIDE / "B1_motion_guide_3d.html").read_text(encoding="utf-8")
                html = html.replace("</body>", '<script src="/live.js"></script></body>')
                self._send(200, html.encode(), "text/html; charset=utf-8")
            elif self.path == "/live.js":
                self._send(200, (GUIDE / "live.js").read_bytes(), "application/javascript; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            name = self.path.strip("/").removeprefix("api/")
            if name not in routes:
                return self._send(404, b"{}", "application/json")
            n = int(self.headers.get("Content-Length", 0) or 0)
            a = json.loads(self.rfile.read(n) or b"{}")
            if name == "restart":
                sess.abort.set()          # interrupt whatever the page was waiting for
            with sess.lock:
                if name == "restart":
                    sess.abort.clear()
                try:
                    res = routes[name](a)
                except Exception as e:  # noqa
                    say(f"ERROR in {name}: {e}"); res = dict(ok=False, error=str(e))
            self._send(200, json.dumps(res).encode(), "application/json")
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="serial port, e.g. COM4 (default: first Arduino found)")
    ap.add_argument("--http", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    tag = time.strftime("%Y%m%d_%H%M%S")
    log = open(RESULTS / f"b1_live_web_{tag}.log", "w")
    b = Board(a.port); r = Reader(b, log)
    sess = Session(b, r, tag)
    srv = ThreadingHTTPServer(("127.0.0.1", a.http), make_handler(sess))
    url = f"http://127.0.0.1:{a.http}/"
    say(f"board on {b.port}; open {url} and press Start in the page. Ctrl-C here to stop.")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        r.stop.set(); time.sleep(0.3); b.close(); log.close(); say("stopped")


if __name__ == "__main__":
    main()
