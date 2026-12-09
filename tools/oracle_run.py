"""Run analyze() with a noisy ground-truth 'detector' (stand-in for a good YOLO model).

usage: python oracle_run.py synth.mp4 out.analysis.json.gz
Noise: 1.5 px box jitter, 4% missed players, 12% missed ball, 3% false-positive ball in the crowd, referee labelled.
"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from soccer_active_play.detectors import BALL, GOALKEEPER, PLAYER, REFEREE, Det
from soccer_active_play.pipeline import analyze


class Oracle:
    has_referee = True  # like the trained model: outputs referee + goalkeeper classes

    def __init__(self, gt_path, seed=3):
        self.gt = json.load(open(gt_path))["frames"]
        self.i = 0
        self.rng = np.random.default_rng(seed)

    def detect(self, frame):
        g = self.gt[self.i]
        self.i += 1
        r = self.rng
        dets = []
        for p in g["players"]:
            if r.random() < 0.04:
                continue
            (fu, fv), (hu, hv) = p["foot"], p["head"]
            h = abs(fv - hv)
            cx = (fu + hu) / 2
            box = np.array([cx - 0.17 * h, min(fv, hv), cx + 0.17 * h, max(fv, hv)]) + r.normal(0, 1.5, 4)
            label = PLAYER
            if p["id"] == 22:
                label = REFEREE
            elif p["id"] in (0, 11):  # goalkeepers; model mislabels them as player 15% of the time
                label = GOALKEEPER if r.random() > 0.15 else PLAYER
            dets.append(Det(box, 0.9, label))
        u, v = g["ball"]["uv"]
        if r.random() > 0.12:
            dets.append(Det(np.array([u - 3, v - 3, u + 3, v + 3]) + r.normal(0, 0.7, 4), 0.6, BALL))
        if r.random() < 0.03:
            x, y = r.uniform(0, 1280), r.uniform(120, 250)
            dets.append(Det(np.array([x - 3, y - 3, x + 3, y + 3]), 0.45, BALL))
        return dets


if __name__ == "__main__":
    video, out = sys.argv[1], sys.argv[2]
    analyze(video, Oracle(video + ".gt.json"), out)
