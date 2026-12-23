"""Zoom, horizon and pan for every frame, so that distances and directions on the pitch hold while the camera zooms.

Focal length: a camera that turns on the spot moves the background by a homography that depends only on the rotation and
the focal lengths, so frames a fraction of a second apart give the focal length with no pitch markings needed.

Ground scale: with a camera at a fixed height, person height = k * (foot row - horizon row) with the same k in the whole
clip. Fitting one k and a horizon per frame is far steadier than fitting both per frame.

Pan: the same rotations, added up, say which way the camera points compared with the first frame.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from soccer_active_play.camera import apply
from soccer_active_play.ground import GroundModel
from soccer_active_play.pipeline import Progress, open_video

MIN_MATCHES, MAX_REL_SD = 40, 0.015


class TiltedGround(GroundModel):
    """GroundModel that also accounts for the camera looking down, known from the horizon row and the focal length."""

    def __init__(self, meta, rec):
        super().__init__(meta["W"], meta["H"], meta["hfov"], meta["player_height_m"], k=rec["gp"][0], y0=rec["gp"][1])
        if rec.get("fl"):  # measured zoom of this frame instead of the assumed --hfov
            self.f = rec["fl"]
        self.tan = (self.H / 2 - self.y0) / self.f
        self.cos = 1 / np.hypot(1, self.tan)

    def to_ground(self, x, y):
        """Pixel(s) on the pitch -> (X right, Z away) in yards from the camera. Scalars or arrays."""
        h = np.maximum(self.k * (np.asarray(y, float) - self.y0), 2.0)
        X, Z = (x - self.cx) * self.Hp / (h * self.cos), (self.f - (y - self.H / 2) * self.tan) * self.Hp / h
        return (float(X), float(Z)) if np.ndim(X) == 0 else (X, Z)

    def from_ground(self, X, Z):
        q = self.f * (1 + self.tan ** 2) / np.maximum(np.maximum(Z, 0.5) * self.k / self.Hp + self.tan, 1e-3)
        return self.cx + X * self.k * q * self.cos / self.Hp, self.y0 + q


def _features(sift, frame, boxes):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    m = max(H // 60, 4)
    mask = np.zeros_like(g)
    mask[m:H - int(0.05 * H), m:W - m] = 255  # screen recordings have borders and a player bar
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(mask, (int(x1) - 5, int(y1) - 5), (int(x2) + 5, int(y2) + 5), 0, -1)
    return sift.detectAndCompute(g, mask)


def focal_pair(p, q):
    """Focal lengths of two views of a rotating camera from matched points relative to the image centre.

    Returns (f_p, f_q, relative standard error of f_p, rotation matrix from view p to view q).
    """
    def residuals(v):
        r = np.c_[p / np.exp(v[0]), np.ones(len(p))] @ cv2.Rodrigues(v[2:])[0].T
        return (r[:, :2] / r[:, 2:] * np.exp(v[1]) - q).ravel()

    shift = np.median(q - p, axis=0)
    best = None
    for f0 in (900.0, 2000.0):
        s = least_squares(residuals, [np.log(f0), np.log(f0), -shift[1] / f0, shift[0] / f0, 0.0], loss="soft_l1", max_nfev=60)
        if best is None or s.cost < best.cost:
            best = s
    cov = np.linalg.pinv(best.jac.T @ best.jac) * 2 * best.cost / len(p)
    return float(np.exp(best.x[0])), float(np.exp(best.x[1])), float(np.sqrt(cov[0, 0])), cv2.Rodrigues(best.x[2:])[0]


def _match(A, B, size):
    if A[1] is None or B[1] is None or min(len(A[0]), len(B[0])) < MIN_MATCHES:
        return None
    pairs = [m for m in cv2.BFMatcher().knnMatch(A[1], B[1], k=2) if len(m) == 2]
    good = [x for x, y in pairs if x.distance < 0.75 * y.distance]
    if len(good) < MIN_MATCHES:
        return None
    p = np.float32([A[0][x.queryIdx].pt for x in good])
    q = np.float32([B[0][x.trainIdx].pt for x in good])
    hom, inl = cv2.findHomography(p, q, cv2.RANSAC, 2.5)
    if hom is None or inl.sum() < MIN_MATCHES:
        return None
    c = np.array(size, float) / 2
    return p[inl.ravel() == 1] - c, q[inl.ravel() == 1] - c


def sample_step(fps):
    return max(int(round(fps / 3)), 1)


def rotations(video, frames, fps, quiet=False):
    """(focal length in pixels for every frame or None when the camera never turns enough to tell,
    [(i, j, rotation matrix from frame i to frame j)] for neighbouring sampled frames)."""
    step = sample_step(fps)
    cap, _, W, H = open_video(video)
    sift = cv2.SIFT_create(3000)
    est, recent, turns = {}, [], []
    bar = Progress(len(frames), "zoom", quiet=quiet)
    for i, rec in enumerate(frames):
        if not cap.grab():
            break
        if i % step:
            continue
        cur = _features(sift, cap.retrieve()[1], [p[1:5] for p in rec["players"]])
        for j, old in recent:
            pts = _match(old, cur, (W, H))
            if pts is None:
                continue
            fj, fi, sd, R = focal_pair(*pts)
            if sd < MAX_REL_SD and 0.4 * W < min(fi, fj) and max(fi, fj) < 8 * W:
                est.setdefault(j, []).append(fj)
                est.setdefault(i, []).append(fi)
                turns.append((j, i, R))
        recent = (recent + [(i, cur)])[-2:]
        bar.update(i)
    bar.close()
    cap.release()
    if not est:
        return None, turns
    idx = np.array(sorted(est))
    logf = np.log([np.median(est[i]) for i in idx])
    if len(idx) >= 5:  # drop estimates that jump away from their neighbours
        med = np.array([np.median(logf[max(k - 2, 0):k + 3]) for k in range(len(idx))])
        keep = np.abs(logf - med) < 0.08
        idx, logf = idx[keep], logf[keep]
    return np.exp(np.interp(np.arange(len(frames)), idx, logf)), turns


def pan_angles(meta, frames, turns, step):
    """Direction the camera points in every frame, radians to the right of frame 0."""
    tilt = [np.arctan2(meta["H"] / 2 - rec["gp"][1], rec.get("fl") or meta["W"]) if rec["gp"] else 0.0 for rec in frames]
    links = {}
    for i, j, R in turns:
        x, y, z = R.T[:, 2]  # where frame j looks, seen from frame i
        links.setdefault(j, {})[i] = np.arctan2(x, z * np.cos(tilt[i]) - y * np.sin(tilt[i]))
    idx = list(range(0, len(frames), step))
    pan = {0: 0.0}
    for j in idx[1:]:
        known = [pan[i] + d for i, d in links.get(j, {}).items() if i in pan]
        if not known:  # no measured rotation: use the sideways shift of the picture
            i = j - step
            A, B = (np.vstack([np.reshape(frames[n]["cam"], (2, 3)), [0, 0, 1]]) for n in (i, j))
            c = (meta["W"] / 2, meta["H"] / 2)
            shift = apply(np.linalg.inv(A) @ B, [c])[0][0] - c[0]
            known = [pan[i] + np.arctan2(shift, (frames[i].get("fl") or meta["W"]) / np.cos(tilt[i]))]
        pan[j] = float(np.mean(known))
    return np.interp(np.arange(len(frames)), idx, [pan[i] for i in idx])


def ground_scale(frames, W, H):
    """(k, horizon row per frame) with one k for the whole clip. None when there are too few people to fit."""
    foot, height, whole = [], [], []
    for rec in frames:
        b = np.array([p[1:5] for p in rec["players"]], float).reshape(-1, 4)
        b = b[(b[:, 0] > 4) & (b[:, 2] < W - 4) & (b[:, 1] > 4) & (b[:, 3] < H - 15)]  # cut-off people look short
        foot.append(b[:, 3]); height.append(b[:, 3] - b[:, 1])
        whole.append(len(b) >= 5 and np.ptp(b[:, 3]) > 0.12 * H)
    if sum(whole) < 10:
        return None

    def cost(k):
        c = [np.median(np.abs(h - k * (y - np.median(y - h / k))) / h) for y, h, w in zip(foot, height, whole) if w]
        return np.mean(c)

    ks = np.geomspace(0.12, 1.2, 80)
    k = float(ks[int(np.argmin([cost(k) for k in ks]))])
    known = np.array([i for i, y in enumerate(foot) if len(y) >= 3])
    y0 = [np.median(foot[i] - height[i] / k) for i in known]
    return k, gaussian_filter1d(np.interp(np.arange(len(frames)), known, y0), 3.0)


def calibrate(video, meta, frames, quiet=False):
    """Replace the per-frame ground fit in `frames` and add the focal length ('fl') and the pan angle ('pan'). Returns True if zoom was measured."""
    g = ground_scale(frames, meta["W"], meta["H"])
    if g is not None:
        for rec, y0 in zip(frames, g[1]):
            rec["gp"] = [round(g[0], 5), round(float(y0), 2)]
    fl, turns = rotations(video, frames, meta["fps"], quiet)
    for i, rec in enumerate(frames):
        rec["fl"] = None if fl is None else round(float(fl[i]), 1)
    for rec, a in zip(frames, pan_angles(meta, frames, turns, sample_step(meta["fps"]))):
        rec["pan"] = round(float(a), 5)
    return fl is not None
