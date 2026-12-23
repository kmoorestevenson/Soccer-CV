"""What the referee can and cannot see: a view cone on the pitch with the shadows cast by other people.

Everything is top-down in yards. A person is an upright cylinder about as tall as the referee's eyes, so the ground
behind them is hidden all the way out.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

OUTSIDE, VISIBLE, BLOCKED = 0, 1, 2
SEEN, PARTLY, HIDDEN, NOT_IN_VIEW = "seen", "partly blocked", "blocked", "outside view"


@dataclass
class ViewConfig:
    fov_deg: float = 120.0        # full cone: the part both eyes cover
    range_yd: float = 40.0        # how far the map is drawn
    pitch_length_yd: float = 110.0  # goal line to goal line, for the thirds
    body_radius_yd: float = 0.30  # half shoulder width of a blocking person
    min_block_yd: float = 0.6     # nearer "people" are duplicate boxes of the referee


def angle_off(facing, dx, dz):
    """Unsigned angle in degrees between the facing direction and the direction (dx, dz)."""
    return np.degrees(np.abs(np.arctan2(facing[0] * dz - facing[1] * dx, facing[0] * dx + facing[1] * dz)))


def blockers_near(ref, people, cfg):
    """(M, 2) positions relative to the referee of the people who can block their view."""
    rel = np.asarray(people, float).reshape(-1, 2) - np.asarray(ref, float)
    return rel[np.hypot(rel[:, 0], rel[:, 1]) > cfg.min_block_yd]


def classify(ref, facing, people, X, Z, cfg):
    """OUTSIDE / VISIBLE / BLOCKED for every ground point (X, Z), arrays of any shape."""
    dx, dz = np.asarray(X, float) - ref[0], np.asarray(Z, float) - ref[1]
    dist = np.hypot(dx, dz)
    out = np.where((dist <= cfg.range_yd) & (angle_off(facing, dx, dz) <= cfg.fov_deg / 2), VISIBLE, OUTSIDE).astype(np.uint8)
    for bx, bz in blockers_near(ref, people, cfg):
        d = math.hypot(bx, bz)
        along = (dx * bx + dz * bz) / d
        across = np.abs(dx * bz - dz * bx) / d
        # inside the wedge of rays that hit the body, and further away than the body
        t = math.tan(math.asin(min(cfg.body_radius_yd / d, 0.99)))
        out[(out == VISIBLE) & (along > d) & (across <= along * t)] = BLOCKED
    return out


def clear_fraction(ref, target, people, cfg, half_width=0.30, n=41):
    """Share of a target's width (0..1) with an unblocked straight line to the referee."""
    T = np.asarray(target, float) - np.asarray(ref, float)
    d = np.hypot(*T)
    if d < 1e-6:
        return 1.0
    side = np.array([-T[1], T[0]]) / d
    pts = T + np.linspace(-half_width, half_width, n)[:, None] * side
    clear = np.ones(n, bool)
    for b in blockers_near(ref, people, cfg):
        if np.hypot(*b) >= d:
            continue
        L = np.hypot(pts[:, 0], pts[:, 1])
        along = (pts @ b) / L
        across = np.abs(pts[:, 0] * b[1] - pts[:, 1] * b[0]) / L
        clear &= ~((along > 0) & (across < cfg.body_radius_yd))
    return float(clear.mean())


def view_label(off_deg, clear, cfg):
    if off_deg > cfg.fov_deg / 2:
        return NOT_IN_VIEW
    return SEEN if clear >= 0.6 else PARTLY if clear >= 0.2 else HIDDEN


def status(ref, facing, target, others, cfg):
    """How the referee sees one person or spot: (label, clear share, angle off the centre of view, distance in yards)."""
    dx, dz = target[0] - ref[0], target[1] - ref[1]
    off, dist = float(angle_off(facing, dx, dz)), math.hypot(dx, dz)
    clear = clear_fraction(ref, target, others, cfg)
    return view_label(off, clear, cfg), clear, off, dist
