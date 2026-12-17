"""Week 3: why the original gestures fail live, measured from data already in the repo (no board needed).

1. intensity of the 36 labelled live Nano attempts (results/b1_match_*.json) against 6DMG visitors;
2. accuracy of each model on recorded visitors when their movement is scaled down (acc about its mean, gyro);
3. shape match of the live attempts with the 6DMG templates, and a search over all 48 axis maps;
4. the firmware's segmentation rule applied to 6DMG recordings (is the cut a problem?).
    python week3_gap_b1.py      -> results/b1_week3_gap.md
"""
from __future__ import annotations

import glob
import itertools
import json
from pathlib import Path

import numpy as np

import b1sim
import data6dmg as D
import nano_dataset as N
from build_templates import segment
from train_base_robust import scaled_seq

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
MODELS = ["wide_qat", "wide_norm_qat", "pruned67", "pruned67_norm"]
SCALES = (1.0, 0.7, 0.5, 0.35, 0.25, 0.15)


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
    d = D.load(); y = d["y"]
    vis = np.where(np.isin(d["user"], D.VISITORS) & (y < D.N_BASE))[0]
    out = ["# B1 Week 3: why the original gestures fail live (measured)", "",
           "Built by `python/week3_gap_b1.py` from data already in the repo. No board needed.", ""]
    # 1 intensity
    pa = np.array([np.abs(np.linalg.norm(D.seq(d, i)[:, :3], axis=1) - 1).max() for i in vis])
    pg = np.array([np.linalg.norm(D.seq(d, i)[:, 3:], axis=1).max() for i in vis])
    du = d["lengths"][vis] / 60.0
    live = []
    for f in sorted(glob.glob(str(RES / "b1_match_*.json"))):
        J = json.loads(Path(f).read_text()); hz = J.get("stream_hz", 99.0)
        for at in J["attempts"]:
            raw = np.array(at["raw"], np.float32); t = np.arange(len(raw)) * 1e6 / hz
            v = N.map_axes(raw, J["map"], J["gyro_bias"])
            segs = N.fw_segment(v, t, **N.SEG_DEFAULT)
            s, e = max(segs, key=lambda p: p[1] - p[0]) if segs else (0, len(v))
            rb = raw.copy(); rb[:, 3:] = (rb[:, 3:] - np.array(J["gyro_bias"])) * N.DEG
            live.append(dict(y=D.GESTURES.index(at["gesture"]), found=bool(segs), seg=v[s:e], board=rb, **N.stats(v[s:e], (e - s) / hz)))
    la = np.array([r["peak_acc_g"] for r in live]); lg = np.array([r["peak_gyro"] for r in live]); ld = np.array([r["dur_s"] for r in live])
    fnd = np.array([r["found"] for r in live])
    out += ["## 1. The live gestures were about four times gentler than the dataset", "",
            "| | recordings | peak movement acceleration, g (p10 / median / p90) | peak rotation, rad/s | duration, s |", "|---|---|---|---|---|",
            "| 6DMG visitors, 14 base gestures | %d | %.2f / %.2f / %.2f | %.1f / %.1f / %.1f | %.2f / %.2f / %.2f |" % (len(vis), *np.percentile(pa, [10, 50, 90]), *np.percentile(pg, [10, 50, 90]), *np.percentile(du, [10, 50, 90])),
            "| live Nano attempts, 2026-12-05 | %d | %.2f / %.2f / %.2f | %.1f / %.1f / %.1f | %.2f / %.2f / %.2f |" % (len(live), *np.percentile(la, [10, 50, 90]), *np.percentile(lg, [10, 50, 90]), *np.percentile(ld, [10, 50, 90])), "",
            "Median live movement is %.0f %% of the dataset's, median rotation %.0f %%. In %d of the %d attempts the board's motion threshold found no movement at all." % (100 * np.median(la) / np.median(pa), 100 * np.median(lg) / np.median(pg), int((~fnd).sum()), len(live)), ""]
    # 2 accuracy vs amplitude
    out += ["## 2. Recorded visitors, movement scaled down (int8 firmware path, 980 recordings)", "",
            "| model | " + " | ".join("%.0f %%" % (100 * s) for s in SCALES) + " | live attempts (36) |", "|---|" + "---|" * (len(SCALES) + 1)]
    for m in MODELS:
        p = HERE.parent / "models" / m / "model_blob.bin"
        if not p.exists():
            continue
        L = b1sim.Learner(p.read_bytes())
        row = ["%.3f" % float((L.predict_int8_batch(np.stack([L.preprocess(scaled_seq(D.seq(d, i), s)) for i in vis])) == y[vis]).mean()) for s in SCALES]
        pl = L.predict_int8_batch(np.stack([L.preprocess(r["seg"]) for r in live]))
        ok = pl == np.array([r["y"] for r in live])
        out.append(f"| {m} | " + " | ".join(row) + " | %d/36 (%d of them swipe_right) |" % (ok.sum(), int((ok & (pl == 0)).sum())))
    out += ["", "`*_norm*` models use the intensity normalisation in `b1_preprocess` (blob version 2). Scaling: acc about its mean over the recording, gyro about zero.", ""]
    # 3 shape + axis map
    TP = np.load(HERE.parent / "models" / "b1_templates.npz"); TPL, SC = TP["tpl"], TP["scale"]
    perms = [(p, s) for p in itertools.permutations(range(3)) for s in itertools.product([1, -1], repeat=3)]
    cur = ((0, 2, 1), (1, 1, 1), (2, 0, 1), (1, 1, -1))            # AXIS 1 3 2 3 1 -2

    def own(pa_, sa_, pg_, sg_):
        A, G = [], []
        for r in live:
            v = np.zeros_like(r["board"])
            for i in range(3):
                v[:, i] = r["board"][:, pa_[i]] * sa_[i]; v[:, 3 + i] = r["board"][:, 3 + pg_[i]] * sg_[i]
            sg = segment(v) / SC; t = TPL[r["y"]] / SC
            A.append(corr(sg[:, :3], t[:, :3])); G.append(corr(sg[:, 3:], t[:, 3:]))
        return float(np.mean(A)), float(np.mean(G))
    a0, g0 = own(*cur)
    bestA = sorted(((own(p, s, cur[2], cur[3])[0], [(pp + 1) * ss for pp, ss in zip(p, s)]) for p, s in perms), reverse=True)[:3]
    bestG = sorted(((own(cur[0], cur[1], p, s)[1], [(pp + 1) * ss for pp, ss in zip(p, s)]) for p, s in perms), reverse=True)[:3]
    va, vg = [], []
    for i in vis[::7]:
        sg = segment(D.seq(d, i)) / SC; t = TPL[y[i]] / SC
        va.append(corr(sg[:, :3], t[:, :3])); vg.append(corr(sg[:, 3:], t[:, 3:]))
    out += ["## 3. Shape of the live signals against the 6DMG templates (correlation, amplitude-free)", "",
            "| | acceleration | rotation |", "|---|---|---|",
            "| 6DMG visitors with their own gesture's template | %.2f | %.2f |" % (np.mean(va), np.mean(vg)),
            "| live attempts, axis map on the board (1 3 2 / 3 1 -2) | %.2f | %.2f |" % (a0, g0),
            "| live attempts, best of all 48 acc maps / 48 gyro maps | %.2f with %s | %.2f with %s |" % (bestA[0][0], bestA[0][1], bestG[0][0], bestG[0][1]), "",
            "The gyro map on the board is the best of the 48. No acceleration map comes near the dataset's own score, so a wrong axis map does not "
            "explain it. A likely reason (not tested): at 0.1-0.3 g of movement the accelerometer mostly sees the tilt of the board, not the stroke. "
            "The live attempts differ from the dataset in shape as well as in size, and no model scores them (table 2, last column). "
            "Whether dataset-like gestures on the Nano are recognised is therefore still open: record them with "
            "`python nano_dataset.py record` and score them with `python nano_dataset.py eval`.", ""]
    # 4 segmentation
    L = b1sim.Learner((HERE.parent / "models" / "wide_qat" / "model_blob.bin").read_bytes())
    full, crop, ns = [], [], []
    for i in vis:
        x = D.seq(d, i)
        # 6DMG recordings stop when the button is released, often still moving: add 0.5 s of rest so the rule can end
        rest = np.zeros((30, 6), np.float32); rest[:, :3] = x[-1, :3] / (np.linalg.norm(x[-1, :3]) + 1e-9)
        xp = np.concatenate([x, rest]); t = np.arange(len(xp)) * 1e6 / 60.0
        segs = [(s_, min(e_, len(x))) for s_, e_ in N.fw_segment(xp, t, **N.SEG_DEFAULT)]; ns.append(len(segs))
        s, e = max(segs, key=lambda p: p[1] - p[0]) if segs else (0, len(x))
        full.append(L.preprocess(x)); crop.append(L.preprocess(x[s:e]))
    ns = np.array(ns)
    out += ["## 4. The firmware's segmentation is not the problem", "",
            "The board's motion-threshold rule applied to the 980 visitor recordings: one movement in %d, none in %d, two in %d. Accuracy on the whole "
            "recording %.3f, on the firmware's cut %.3f (`wide_qat`)." % ((ns == 1).sum(), (ns == 0).sum(), (ns >= 2).sum(),
            float((L.predict_int8_batch(np.stack(full)) == y[vis]).mean()), float((L.predict_int8_batch(np.stack(crop)) == y[vis]).mean())), ""]
    (RES / "b1_week3_gap.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
