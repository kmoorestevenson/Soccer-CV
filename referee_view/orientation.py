"""Referee body orientation from a body-pose model, as a direction on the pitch.

One camera only sees the shoulder line foreshortened, so the two parts of the facing direction come from different cues:

  * towards / away from the camera: signed shoulder width in the image. Left shoulder on the image's right side means
    we see the front. Full width = square on, zero width = side on.
  * left / right: shoulder width alone cannot tell which side, so the sign comes from the nose sitting ahead of the
    shoulders, knees bending forwards, and the running direction. When these disagree or are weak the sideways part
    shrinks towards zero instead of guessing a side.

Directions are unit vectors (X right, Z away from the camera) in the same ground frame as soccer_active_play.ground.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# COCO keypoint ids
NOSE, L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 0, 5, 6, 11, 12, 13, 14, 15, 16
MIN_KP = 0.5
CROP = 640  # side of the square crop handed to the pose model


class PoseEstimator:
    """Runs a COCO-keypoint YOLO pose model on a crop around one person."""

    def __init__(self, weights="yolo26m-pose.pt", device=None, imgsz=320):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise SystemExit("body pose needs ultralytics: pip install -U ultralytics") from e
        self.model, self.device, self.imgsz = YOLO(weights), device, imgsz

    def keypoints(self, frame, box):
        """(17, 3) array of x, y, confidence in frame pixels, or None."""
        x1, y1, x2, y2 = box
        side = max((y2 - y1) * 1.4, 16.0)
        s = CROP / side
        ox, oy = (x1 + x2) / 2 - side / 2, (y1 + y2) / 2 - side / 2
        A = np.float32([[s, 0, -ox * s], [0, s, -oy * s]])
        crop = cv2.warpAffine(frame, A, (CROP, CROP), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
        r = self.model.predict(crop, imgsz=self.imgsz, conf=0.25, verbose=False, device=self.device)[0]
        if r.keypoints is None or not len(r.boxes):
            return None
        # the crop can contain other people: keep the pose whose box overlaps the referee's best
        want = np.array([(x1 - ox) * s, (y1 - oy) * s, (x2 - ox) * s, (y2 - oy) * s])
        got = r.boxes.xyxy.cpu().numpy()
        iw = np.clip(np.minimum(got[:, 2], want[2]) - np.maximum(got[:, 0], want[0]), 0, None)
        ih = np.clip(np.minimum(got[:, 3], want[3]) - np.maximum(got[:, 1], want[1]), 0, None)
        inter = iw * ih
        iou = inter / ((got[:, 2] - got[:, 0]) * (got[:, 3] - got[:, 1])
                       + (want[2] - want[0]) * (want[3] - want[1]) - inter + 1e-9)
        i = int(np.argmax(iou))
        if iou[i] < 0.4:
            return None
        k = r.keypoints.data[i].cpu().numpy().astype(float)
        k[:, 0] = k[:, 0] / s + ox
        k[:, 1] = k[:, 1] / s + oy
        return k


def shoulder_ratio(kps, height):
    """Signed shoulder width / body height: positive = front towards the camera. None when not visible."""
    if kps is None or min(kps[L_SH, 2], kps[R_SH, 2]) < MIN_KP or height <= 0:
        return None
    return float((kps[L_SH, 0] - kps[R_SH, 0]) / height)


def side_evidence(kps, height, vx=0.0):
    """Evidence that the person faces image right (+) or left (-), roughly in -1..1.

    vx: sideways speed over the ground in body heights per second (camera motion removed).
    """
    ev = 0.0
    if kps[NOSE, 2] >= 0.15:
        mid = (kps[L_SH, 0] + kps[R_SH, 0]) / 2
        # 0.05 body heights is about how far the nose leads the shoulders of someone side on
        ev += min(kps[NOSE, 2] / 0.5, 1.0) * np.clip((kps[NOSE, 0] - mid) / height / 0.05, -1.5, 1.5)
    for hip, knee, ank in ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK)):
        if min(kps[hip, 2], kps[knee, 2], kps[ank, 2]) >= MIN_KP:
            bend = kps[knee, 0] - (kps[hip, 0] + kps[ank, 0]) / 2
            ev += 0.6 * np.clip(bend / height / 0.05, -1.5, 1.5)
    ev += 0.8 * np.clip(vx / 1.0, -1.5, 1.5)
    return float(np.clip(ev, -1.0, 1.0))


def facing_vector(ratio, side, full_width, ray):
    """Facing direction (X, Z) on the ground.

    ratio: shoulder_ratio; side: side_evidence; full_width: shoulder ratio of this person seen square on;
    ray: angle of the camera's line of sight to the person, atan2(X, Z).
    """
    away = float(np.clip(-ratio / full_width, -1.0, 1.0))
    across = math.sqrt(1.0 - away * away) * side
    # (across, away) is relative to the line of sight; rotate into the ground frame
    v = np.array([across * math.cos(ray) + away * math.sin(ray), -across * math.sin(ray) + away * math.cos(ray)])
    n = np.linalg.norm(v)
    return v / n if n > 1e-3 else None


def full_shoulder_width(ratios):
    """This person's square-on shoulder ratio: near the widest seen in the clip, kept inside human limits."""
    r = [abs(v) for v in ratios if v is not None]
    return float(np.clip(np.percentile(r, 90), 0.16, 0.22)) if len(r) >= 10 else 0.185


def smooth_directions(vecs, sigma=4.0, max_gap=12):
    """Gaussian-smooth unit vectors over time and fill gaps up to max_gap frames. None = no direction known."""
    n = len(vecs)
    have = np.array([v is not None for v in vecs], bool)
    V = np.array([v if v is not None else (0.0, 0.0) for v in vecs], float).reshape(-1, 2)
    idx = np.flatnonzero(have)
    out = [None] * n
    if not len(idx):
        return out
    r = int(max(3 * sigma, max_gap))
    for i in range(n):
        if np.abs(idx - i).min() > max_gap:
            continue
        a, b = max(i - r, 0), min(i + r + 1, n)
        w = np.exp(-0.5 * ((np.arange(a, b) - i) / sigma) ** 2) * have[a:b]
        m = (w[:, None] * V[a:b]).sum(0)
        norm = np.linalg.norm(m)
        if norm > 0.2 * w.sum() and norm > 0:
            out[i] = m / norm
    return out
