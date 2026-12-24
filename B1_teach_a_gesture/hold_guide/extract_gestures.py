"""Build gestures.json for the B1 motion guide page (index.html in this folder).

For each of the 20 6DMG gestures it picks one typical recording from the 14 pre-training users (the trial whose
resampled position, rotation and acceleration are closest to the per-gesture median) and stores its position,
orientation quaternions, acceleration and rotation rate, so the page can animate how the gesture is performed.

    python extract_gestures.py        # needs data/raw/Motion Gesture/mat/matR (see PROJECT_HISTORY.md section 7)
"""
import glob, os, re, json, numpy as np, scipy.io as sio
from pathlib import Path
D = str(Path(__file__).resolve().parents[2] / "data" / "raw" / "Motion Gesture" / "mat" / "matR")
NAMES = ["swipe_right","swipe_left","swipe_up","swipe_down","swipe_upright","swipe_upleft","swipe_downright","swipe_downleft",
         "poke_right","poke_left","poke_up","poke_down","v_shape","x_shape","circle_hor_cw","circle_hor_ccw","circle_ver_cw",
         "circle_ver_ccw","twist_cw","twist_ccw"]
PRE = ["B1","B2","C2","D1","J2","J3","M1","M2","R2","S1","T1","T2","W1","Y1"]
pat = re.compile(r"g(\d\d)_([A-Z]\d)_t(\d\d)\.mat$")
def qmul(a,b):
    w1,x1,y1,z1=a; w2,x2,y2,z2=b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])
def R(q):
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
def rs(a,n=48):
    t=np.linspace(0,1,a.shape[1]); u=np.linspace(0,1,n)
    return np.stack([np.interp(u,t,r) for r in a])
by={}
for f in sorted(glob.glob(D+"/*.mat")):
    m=pat.search(os.path.basename(f)); g,u=int(m.group(1)),m.group(2)
    if u in PRE: by.setdefault(g,[]).append((u,int(m.group(3)),sio.loadmat(f)["gest"]))
out=[]
for g in range(20):
    trials=by[g]; F=[]
    for u,t,G in trials:
        p=G[1:4]-G[1:4,:1]; w=G[11:14]; a=G[8:11]-G[8:11,:1]
        F.append(np.concatenate([rs(p).ravel()*6, rs(w).ravel()/3, rs(a).ravel()]))
    F=np.array(F); med=np.median(F,0); k=int(np.argmin(np.linalg.norm(F-med,axis=1)))
    u,t,G=trials[k]
    q=G[4:8].T.copy(); q/= np.linalg.norm(q,axis=1,keepdims=True)
    fwd=R(q[0])@np.array([0,0,-1.]); yaw=np.arctan2(-fwd[0],-fwd[2])     # heading of the nose at start
    qy=np.array([np.cos(-yaw/2),0,np.sin(-yaw/2),0])                    # undo the heading (rotate about world up)
    Ry=np.eye(3)
    for i in range(1,len(q)):
        if q[i]@q[i-1]<0: q[i]=-q[i]
    p=(Ry@(G[1:4]-G[1:4,:1])).T
    dur=(G[0,-1]-G[0,0])/1000
    out.append(dict(id=g,name=NAMES[g],user=u,trial=t,n=len(q),dur=round(float(dur),2),
        pos=np.round(p,3).tolist(),quat=np.round(q,4).tolist(),
        acc=np.round(G[8:11].T,2).tolist(),gyro=np.round(G[11:14].T,2).tolist()))
    fw=R(q[0])@np.array([0,0,-1.]); pitch=np.degrees(np.arcsin(fw[1]))
    yw=np.degrees(yaw); print(f"yaw0 {yw:+4.0f} {g:2d} {NAMES[g]:16s} {u} t{t:02d} n={len(q):3d} {dur:.2f}s  disp={np.round(p[-1]-p[0],2)} span={np.round(np.ptp(p,0),2)}  start pitch {pitch:+.0f} deg")
json.dump(out,open("gestures.json","w"),separators=(",",":"))
print("bytes", os.path.getsize("gestures.json"))
