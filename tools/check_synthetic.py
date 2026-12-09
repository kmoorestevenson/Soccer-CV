"""Score an analysis file against make_synthetic.py ground truth.

usage: python check_synthetic.py synth.mp4.gt.json synth.analysis.json.gz
"""
import json
import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from soccer_active_play.active_play import ActivePlayConfig, ActivePlayEngine
from soccer_active_play.ground import GroundModel, YD_PER_M
from soccer_active_play.pipeline import load_analysis

gt = json.load(open(sys.argv[1]))
meta, frames = load_analysis(sys.argv[2])
n = min(len(gt["frames"]), len(frames))

# ---- ball tracking
det = err = 0
errs = []
for g, r in zip(gt["frames"][:n], frames[:n]):
    if r["ball"] is not None and r["ball"][2] == 0:
        det += 1
        errs.append(math.dist(r["ball"][:2], g["ball"]["uv"]))
print(f"ball: detected on {det}/{n} frames ({100*det/n:.0f}%), median pixel error {np.median(errs):.1f}px, p95 {np.percentile(errs,95):.1f}px")
tracked = sum(1 for r in frames[:n] if r["ball"] is not None)
print(f"ball: track available (detected or coasting) on {tracked}/{n} frames ({100*tracked/n:.0f}%)")

# ---- map tracks -> GT players (nearest foot point)
def match(r, g):
    pairs = {}
    gts = [p for p in g["players"] if p["id"] < 22]
    for t in r["players"]:
        fx, fy = (t[1] + t[3]) / 2, t[4]
        best, bd = None, 1e9
        for p in gts:
            d = math.hypot(fx - p["foot"][0], fy - p["foot"][1])
            if d < bd:
                best, bd = p, d
        if best is not None and bd < 0.5 * max(t[4] - t[2], 10):
            pairs[t[0]] = best
    return pairs

# ---- distance accuracy
rel, ab = [], []
for g, r in zip(gt["frames"][:n], frames[:n]):
    if r["ball"] is None or r["ball"][2] != 0 or not r["gp"]:
        continue
    gm = GroundModel(meta["W"], meta["H"], meta["hfov"], meta["player_height_m"])
    gm.k, gm.y0 = r["gp"]
    bx, bz = gm.to_ground(r["ball"][0], r["ball"][1])
    for tid, p in match(r, g).items():
        t = next(t for t in r["players"] if t[0] == tid)
        px, pz = gm.to_ground((t[1] + t[3]) / 2, t[4])
        est = math.hypot(px - bx, pz - bz)
        true = math.hypot(p["X"] - g["ball"]["X"], p["Z"] - g["ball"]["Z"]) * YD_PER_M
        if true < 25:
            ab.append(abs(est - true))
            rel.append(abs(est - true) / max(true, 1))
print(f"distance (pairs within 25 yd, n={len(ab)}): median abs err {np.median(ab):.2f} yd, p90 {np.percentile(ab,90):.2f} yd, median rel err {100*np.median(rel):.0f}%")

# ---- active set vs truth at several radii (hysteresis off => raw geometry)
for R in (3, 5, 8, 12):
    eng = ActivePlayEngine(ActivePlayConfig(radius_yd=R, exit_margin=0.0, min_active_frames=1))
    tp = fp = fn = 0
    for g, r in zip(gt["frames"][:n], frames[:n]):
        gm = GroundModel(meta["W"], meta["H"], meta["hfov"], meta["player_height_m"])
        if r["gp"]:
            gm.k, gm.y0 = r["gp"]
        players = [(p[0], p[1:5], p[5]) for p in r["players"]]
        active, _ = eng.step(r["f"], players, r["ball"], gm)
        if r["ball"] is None or r["ball"][2] != 0:
            continue
        for tid, p in match(r, g).items():
            true_active = math.hypot(p["X"] - g["ball"]["X"], p["Z"] - g["ball"]["Z"]) * YD_PER_M <= R
            est_active = tid in active
            tp += true_active and est_active
            fp += est_active and not true_active
            fn += true_active and not est_active
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    print(f"R={R:>2} yd: precision {prec:.2f}  recall {rec:.2f}  (tp {tp}, fp {fp}, fn {fn})")

# ---- camera pan
yaw = np.array([g["yaw"] for g in gt["frames"][:n]])
tx = np.array([-(r["cam"][2]) for r in frames[:n]])  # cumulative x shift of reference in px
print(f"camera: GT yaw range {np.degrees(yaw.min()):.0f}..{np.degrees(yaw.max()):.0f} deg; estimated pan range {tx.min():.0f}..{tx.max():.0f} px; "
      f"corr(yaw, pan) = {np.corrcoef(yaw, tx)[0,1]:.3f}; frames with LK fail: {sum(1 for r in frames if not r['cam_ok'])}")

# ---- ID stability
ids = {}
for g, r in zip(gt["frames"][:n], frames[:n]):
    for tid, p in match(r, g).items():
        ids.setdefault(p["id"], set()).add(tid)
print("track IDs per true player (1 = perfectly stable): mean %.2f, max %d" % (np.mean([len(v) for v in ids.values()]), max(len(v) for v in ids.values())))
