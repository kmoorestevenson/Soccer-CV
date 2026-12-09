"""Pixels -> yards on the pitch, calibrated from the players themselves.

A radius in yards is meaningless in pixels: scale changes with depth (near touchline vs far touchline) and
with zoom. For a camera with ~no roll, a standing player's pixel height h is linear in the row of their feet:

    h = k * (y_foot - y0)         (y0 = horizon row)

so we fit k, y0 robustly from all tracked players each frame (smoothed over time), then assume an average
player height Hp to get metric ground coordinates (pinhole model, flat pitch):

    Z = f * Hp / h          (depth)      X = (x - cx) * Hp / h     (lateral)

f comes from an assumed horizontal field of view (--hfov). It only affects the depth axis scale; lateral
scale comes straight from player heights. Expect roughly +-10-15% distance error; replace with a
line-based pitch homography if you need survey-grade numbers.
"""
from __future__ import annotations

import math

import numpy as np

YD_PER_M = 1.0936133


class GroundModel:
    def __init__(self, width, height, hfov_deg=70.0, player_height_m=1.78, alpha=0.1, k=None, y0=None):
        self.W, self.H = width, height
        self.hfov = hfov_deg
        self.Hp = player_height_m * YD_PER_M
        self.f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
        self.cx = width / 2
        self.alpha = alpha
        self.k, self.y0 = k, y0

    @property
    def ready(self):
        return self.k is not None and self.y0 is not None and self.k > 0

    def update(self, foot_y, h):
        """foot_y, h: arrays of player foot rows and bbox heights (pixels) in the current frame."""
        foot_y, h = np.asarray(foot_y, float), np.asarray(h, float)
        if len(h) < 3:
            return
        y0_prev = self.y0 if self.y0 is not None else -0.1 * self.H
        fit = None
        if len(h) >= 5 and np.ptp(foot_y) > 0.12 * self.H:
            keep = np.ones(len(h), bool)
            sl = ic = None
            for _ in range(3):
                A = np.vstack([foot_y[keep], np.ones(keep.sum())]).T
                if keep.sum() < 4:
                    break
                sl, ic = np.linalg.lstsq(A, h[keep], rcond=None)[0]
                res = h - (sl * foot_y + ic)
                mad = np.median(np.abs(res[keep])) + 1e-6
                keep = np.abs(res) < max(3 * 1.4826 * mad, 0.1 * h.mean())
            if sl is not None and sl > 0:
                y0 = -ic / sl
                if -3 * self.H < y0 < foot_y.min() - 0.03 * self.H:
                    fit = (float(sl), float(y0))
        if fit is None:  # too little depth spread to see the slope: hold horizon, re-fit scale only
            u = np.maximum(foot_y - y0_prev, 1.0)
            fit = (float(np.median(h / u)), float(y0_prev))
        if not self.ready:
            self.k, self.y0 = fit
        else:
            a = self.alpha
            self.k = (1 - a) * self.k + a * fit[0]
            self.y0 = (1 - a) * self.y0 + a * fit[1]

    def _h(self, y):
        return max(self.k * (y - self.y0), 2.0)

    def to_ground(self, x, y):
        """Pixel (x, y) assumed to lie on the pitch -> (X, Z) in yards (camera-centred)."""
        h = self._h(y)
        return (x - self.cx) * self.Hp / h, self.f * self.Hp / h

    def from_ground(self, X, Z):
        Z = max(Z, 0.5)
        h = self.f * self.Hp / Z
        return self.cx + X * h / self.Hp, self.y0 + h / self.k

    def circle_px(self, x, y, radius_yd, n=72):
        """Image polygon of a ground-plane circle of radius_yd centred on pixel (x, y)."""
        X0, Z0 = self.to_ground(x, y)
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        pts = [self.from_ground(X0 + radius_yd * math.cos(a), Z0 + radius_yd * math.sin(a)) for a in t]
        return np.array(pts, np.float32)

    def params(self):
        return [round(self.k, 5), round(self.y0, 3)] if self.ready else None
