"""Build B1_motion_guide.html: one self-contained page (no internet, no server) that replays a typical real
6DMG recording of each of the 20 gestures from the optical tracker, with the dataset's median timing and size.
Run from anywhere:  python build_motion_guide.py
"""
import glob, json, os, re
import numpy as np
import scipy.io as sio
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MAT = os.path.join(ROOT, "data", "raw", "Motion Gesture", "mat", "matR")
NAMES = ["swipe_right", "swipe_left", "swipe_up", "swipe_down", "swipe_upright", "swipe_upleft", "swipe_downright",
         "swipe_downleft", "poke_right", "poke_left", "poke_up", "poke_down", "v_shape", "x_shape", "circle_hor_cw",
         "circle_hor_ccw", "circle_ver_cw", "circle_ver_ccw", "twist_cw", "twist_ccw"]
PRE = ["B1", "B2", "C2", "D1", "J2", "J3", "M1", "M2", "R2", "S1", "T1", "T2", "W1", "Y1"]  # pre-training users
pat = re.compile(r"g(\d\d)_([A-Z]\d)_t(\d\d)\.mat$")

HOW = {
 "swipe_right": ["Start with the arm a little to your left, kit pointing at the screen.",
                 "Sweep the whole arm to the right in one quick stroke. Let the kit's nose turn right with it, like a torch beam sweeping across a wall.",
                 "Stop at the right and hold still. Do not come back."],
 "swipe_left": ["Start with the arm a little to your right.",
                "Sweep to the left in one quick stroke; the nose turns left with it (the hand comes a little closer to your body).",
                "Stop and hold. Do not come back."],
 "swipe_up": ["Start with the hand low, at about belly height.", "Sweep straight up in one quick stroke; the nose tips up as you go.", "Stop high and hold."],
 "swipe_down": ["Start with the hand high, at about eye height.", "Sweep straight down, fast (this is the hardest-hitting swipe); the nose tips down.", "Stop low and hold."],
 "swipe_upright": ["Start low and to your left.", "One quick diagonal stroke up and to the right; the nose turns right and tips up.", "Stop and hold."],
 "swipe_upleft": ["Start low and to your right.", "One quick diagonal stroke up and to the left; the nose turns left and tips up.", "Stop and hold."],
 "swipe_downright": ["Start high and to your left.", "One quick diagonal stroke down and to the right; the nose turns right and tips down.", "Stop and hold."],
 "swipe_downleft": ["Start high and to your right.", "One quick diagonal stroke down and to the left; the nose turns left and tips down.", "Stop and hold."],
 "poke_right": ["Start in the middle, pointing at the screen.", "Jab out to the right and straight back to the start in one motion, with no pause at the far point. The nose turns right and back.", "Hold still at the start."],
 "poke_left": ["Start in the middle.", "Jab out to the left and straight back in one motion, no pause at the far point. The nose turns left and back.", "Hold still."],
 "poke_up": ["Start in the middle.", "Jab up and straight back down to the start in one motion, no pause at the top. The nose tips up and back.", "Hold still."],
 "poke_down": ["Start in the middle.", "Jab down and straight back up in one motion, no pause at the bottom. The nose tips down and back.", "Hold still."],
 "v_shape": ["Start at the top left.", "Draw a V in one continuous motion: down-right to the bottom point, then up-right to the top right.", "Do not stop at the bottom point. Hold still at the end."],
 "x_shape": ["Start at the top left.", "Stroke 1: down-right to the bottom right. Keep moving: go straight up to the top right. Stroke 2: down-left to the bottom left.",
             "One continuous motion with no stops at the corners. Hold still at the end."],
 "circle_hor_cw": ["Tip the kit's nose up steeply, as the dataset users did.", "Draw a flat circle parallel to the floor: start at the point nearest your body, go RIGHT, then AWAY from you, then LEFT, then back toward you to the start.",
                   "Seen from above this turns anticlockwise. The dataset calls it 'clockwise', so follow the motion, not the word."],
 "circle_hor_ccw": ["Tip the kit's nose up steeply.", "Draw a flat circle parallel to the floor: start at the point nearest your body, go LEFT, then AWAY from you, then RIGHT, then back toward you.",
                    "Seen from above this turns clockwise. The dataset calls it 'anticlockwise', so follow the motion, not the word."],
 "circle_ver_cw": ["Imagine a wall in front of you.", "Draw a circle on it, clockwise as you see it: start at the TOP, go right, down, left and back up to the top.", "One smooth loop, then hold still."],
 "circle_ver_ccw": ["Imagine a wall in front of you.", "Draw a circle anticlockwise as you see it: start at the TOP, go left, down, right and back up.", "One smooth loop, then hold still."],
 "twist_cw": ["Keep the arm still; only the wrist moves.", "Turn the wrist sharply clockwise (as you look along your arm) by about 100 degrees and straight back, in one flick.",
              "The turn AND the return are both part of the gesture. Do not pause at the turned position."],
 "twist_ccw": ["Keep the arm still; only the wrist moves.", "Turn the wrist sharply anticlockwise by about 110 degrees and straight back, in one flick.",
               "The turn and the return are both part of the gesture. Do not pause in between."],
}


def rel_rot(q):
    r = Rot.from_quat(q[:, [1, 2, 3, 0]])
    return np.degrees((r * r[0].inv()).as_rotvec())  # world frame: x=pitch(nose up +), y=yaw(left +), z=roll(anticlockwise as you see it +)


def nose_pitch(q0):
    R = Rot.from_quat(q0[[1, 2, 3, 0]]).as_matrix()
    f = R @ np.array([0, 0, -1.0])
    return float(np.degrees(np.arcsin(np.clip(f[1], -1, 1))))


by = {}
for f in sorted(glob.glob(os.path.join(MAT, "*.mat"))):
    m = pat.search(os.path.basename(f))
    g, u = int(m.group(1)), m.group(2)
    if u in PRE:
        by.setdefault(g, []).append(sio.loadmat(f)["gest"])

out = []
for g in range(20):
    feats, stats = [], []
    for G in by[g]:
        p = G[1:4] - G[1:4, :1]
        rr = rel_rot(G[4:8].T)
        pk = rr[np.argmax(np.linalg.norm(rr, axis=1))]
        stats.append([(G[0, -1] - G[0, 0]) / 1000, *(np.ptp(G[1:4], 1) * 100), *pk,
                      np.degrees(np.linalg.norm(G[11:14], axis=0)).max(),
                      np.abs(np.linalg.norm(G[8:11], axis=0) - 1).max(), nose_pitch(G[4:8, 0])])
        u = np.linspace(0, 1, 40); t = np.linspace(0, 1, p.shape[1])
        feats.append(np.concatenate([np.interp(u, t, r) for r in p] + [np.interp(u, t, r) / 100 for r in rr.T]))
    feats, stats = np.array(feats), np.median(np.array(stats), 0)
    k = int(np.argmin(np.linalg.norm(feats - np.median(feats, 0), axis=1)))  # most typical trial
    G = by[g][k]
    pos = (G[1:4] - G[1:4, :1]).T * 100
    rot = rel_rot(G[4:8].T)
    tt = (G[0] - G[0, 0]) / 1000
    tt = tt / tt[-1] * stats[0]  # play the typical trial at the dataset's median duration
    out.append(dict(name=NAMES[g], how=HOW[NAMES[g]], dur=round(stats[0], 2),
                    span=[round(v) for v in stats[1:4]], turn=[round(v) for v in stats[4:7]],
                    gyro=round(stats[7]), acc=round(stats[8], 2), pitch0=round(stats[9]),
                    t=np.round(tt, 3).tolist(), pos=np.round(pos, 1).tolist(), rot=np.round(rot, 1).tolist()))
    print(f"{NAMES[g]:16s} dur {stats[0]:.2f}s span {np.round(stats[1:4])} turn {np.round(stats[4:7])} start pitch {stats[9]:+.0f}")

data = json.dumps(out, separators=(",", ":"))
for tpl, dst in (("template.html", "B1_motion_guide.html"), ("template3d.html", "B1_motion_guide_3d.html")):
    html = open(os.path.join(HERE, tpl), encoding="utf-8").read().replace("/*__DATA__*/null", data)
    open(os.path.join(HERE, dst), "w", encoding="utf-8").write(html)
    print("wrote", dst, os.path.getsize(os.path.join(HERE, dst)), "bytes")
