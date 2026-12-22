"""Zoom and horizon for every frame, so that distances and directions on the pitch hold while the camera zooms.

Focal length: a camera that turns on the spot moves the background by a homography that depends only on the rotation and
the focal lengths, so frames a fraction of a second apart give the focal length with no pitch markings needed.

Ground scale: with a camera at a fixed height, person height = k * (foot row - horizon row) with the same k in the whole
clip. Fitting one k and a horizon per frame is far steadier than fitting both per frame.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from soccer_active_play.pipeline import Progress, open_video

MIN_MATCHES, MAX_REL_SD = 40, 0.015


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

    Returns (f_p, f_q, relative standard error of f_p) or None.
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
    return float(np.exp(best.x[0])), float(np.exp(best.x[1])), float(np.sqrt(cov[0, 0]))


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


def focal_lengths(video, frames, fps, quiet=False):
    """Focal length in pixels for every frame, or None when the camera never moves enough to tell."""
    step = max(int(round(fps / 3)), 1)
    cap, _, W, H = open_video(video)
    sift = cv2.SIFT_create(3000)
    est, recent = {}, []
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
            fj, fi, sd = focal_pair(*pts)
            if sd < MAX_REL_SD and 0.4 * W < min(fi, fj) and max(fi, fj) < 8 * W:
                est.setdefault(j, []).append(fj)
                est.setdefault(i, []).append(fi)
        recent = (recent + [(i, cur)])[-2:]
        bar.update(i)
    bar.close()
    cap.release()
    if not est:
        return None
    idx = np.array(sorted(est))
    logf = np.log([np.median(est[i]) for i in idx])
    if len(idx) >= 5:  # drop estimates that jump away from their neighbours
        med = np.array([np.median(logf[max(k - 2, 0):k + 3]) for k in range(len(idx))])
        keep = np.abs(logf - med) < 0.08
        idx, logf = idx[keep], logf[keep]
    return np.exp(np.interp(np.arange(len(frames)), idx, logf))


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
    """Replace the per-frame ground fit in `frames` and add the focal length ('fl'). Returns True if zoom was measured."""
    g = ground_scale(frames, meta["W"], meta["H"])
    if g is not None:
        for rec, y0 in zip(frames, g[1]):
            rec["gp"] = [round(g[0], 5), round(float(y0), 2)]
    fl = focal_lengths(video, frames, meta["fps"], quiet)
    for i, rec in enumerate(frames):
        rec["fl"] = None if fl is None else round(float(fl[i]), 1)
    return fl is not None
