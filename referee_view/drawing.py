"""Draws the view cone on the pitch, and a side panel with the top-down map and the call card."""
from __future__ import annotations

import cv2
import numpy as np

from .visibility import BLOCKED, HIDDEN, NOT_IN_VIEW, OUTSIDE, PARTLY, SEEN, VISIBLE, classify

# BGR
COL_VISIBLE, COL_BLOCKED = (255, 215, 70), (50, 50, 235)
COL_LABEL = {SEEN: COL_VISIBLE, PARTLY: (0, 170, 255), HIDDEN: COL_BLOCKED, NOT_IN_VIEW: (170, 170, 170)}
COL_REF, COL_SPOT, COL_OFF = (0, 235, 255), (255, 255, 255), (92, 92, 92)
PANEL, GREY = (32, 32, 32), (175, 175, 175)
FONT = cv2.FONT_HERSHEY_SIMPLEX
STEP = 4  # the on-pitch overlay is worked out on every 4th pixel


def _text(img, s, x, y, scale, col=(255, 255, 255), thick=1):
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, col, thick, cv2.LINE_AA)


def _tint(img, cls, alpha):
    """Blend the visible / blocked colours into img (uint8, in place); blocked areas also get stripes."""
    layer, mask = img.copy(), cls != OUTSIDE
    layer[cls == VISIBLE] = COL_VISIBLE
    layer[cls == BLOCKED] = COL_BLOCKED
    img[mask] = cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)[mask]
    yy, xx = np.ogrid[:cls.shape[0], :cls.shape[1]]
    stripes = (cls == BLOCKED) & ((xx + yy) % 12 < 3)
    img[stripes] = COL_BLOCKED


def _overlay_on_pitch(img, st, cfg):
    H, W = img.shape[:2]
    gm = st["gm"]
    y, x = np.mgrid[STEP // 2:H:STEP, STEP // 2:W:STEP].astype(float)
    h = gm.k * (y - gm.y0)
    ok = h > 4
    h = np.where(ok, h, 1.0)
    cls = classify(st["ref"], st["facing"], st["people"], (x - gm.cx) * gm.Hp / h, gm.f * gm.Hp / h, cfg)
    cls[~ok] = OUTSIDE
    _tint(img, cv2.resize(cls, (W, H), interpolation=cv2.INTER_NEAREST), 0.30)


def _map(st, cfg, size):
    """Top-down map, same way up as the video: away from the camera is up."""
    m = np.full((size, size, 3), (52, 74, 46), np.uint8)
    gm, (rx, rz), R = st["gm"], st["ref"], cfg.range_yd
    s = size / (2 * R)
    py, px = np.mgrid[:size, :size].astype(float)
    X, Z = rx + (px - size / 2) / s, rz - (py - size / 2) / s
    cls = classify(st["ref"], st["facing"], st["people"], X, Z, cfg)
    # ground the camera does not show: nothing is known about who is there
    h = gm.f * gm.Hp / np.maximum(Z, 0.5)
    u, v = gm.cx + X * h / gm.Hp, gm.y0 + h / gm.k
    off = (Z < 0.5) | (u < 0) | (u >= 2 * gm.cx) | (v >= gm.H) | (v < 0)
    m[off] = (44, 44, 44)
    cls_seen = np.where(off, OUTSIDE, cls).astype(np.uint8)
    _tint(m, cls_seen, 0.62)
    m[off & (cls != OUTSIDE)] = COL_OFF

    def at(q):
        return int(size / 2 + (q[0] - rx) * s), int(size / 2 - (q[1] - rz) * s)

    for r in (10, 20, 30):
        cv2.circle(m, (size // 2, size // 2), int(r * s), (120, 130, 120), 1, cv2.LINE_AA)
        _text(m, f"{r}", size / 2 + 3, size / 2 + r * s - 3, 0.38, (180, 190, 180))
    for p in st["players"]:
        c = at(p["pos"])
        cv2.circle(m, c, 6, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(m, c, 5, COL_LABEL[p["label"]], -1, cv2.LINE_AA)
    if st["spot"]:
        cv2.drawMarker(m, at(st["spot"]["pos"]), COL_SPOT, cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA)
    c = (size // 2, size // 2)
    tip = (int(c[0] + 22 * st["facing"][0]), int(c[1] - 22 * st["facing"][1]))
    cv2.arrowedLine(m, c, tip, COL_REF, 3, cv2.LINE_AA, tipLength=0.4)
    cv2.circle(m, c, 7, COL_REF, -1, cv2.LINE_AA)
    return m


def frame_size(W, H):
    """Size of the annotated picture: the video plus a side panel (even numbers, as H.264 needs)."""
    return (W + max(int(0.40 * H), 240) + 1) // 2 * 2, H // 2 * 2


def _panel(st, cfg, call, w, h):
    """Side panel: map, legend, the ball right now, and the call card."""
    p = np.full((h, w, 3), PANEL, np.uint8)
    u = w / 430  # text scale
    pad = int(14 * u)
    size = w - 2 * pad
    _text(p, "Referee's view from above", pad, 34 * u, 0.70 * u)
    _text(p, "Rings every 10 yards", pad, 58 * u, 0.48 * u, GREY)
    y = int(72 * u)
    if st is None:
        _text(p, "Referee or facing not found", pad, y + 30 * u, 0.6 * u, GREY)
    else:
        p[y:y + size, pad:pad + size] = _map(st, cfg, size)
        y += size
        for i, (col, name) in enumerate([(COL_VISIBLE, "Can see"), (COL_BLOCKED, "Blocked"), (COL_OFF, "Off camera")]):
            x = pad + i * size / 3
            cv2.rectangle(p, (int(x), int(y + 12 * u)), (int(x + 16 * u), int(y + 28 * u)), col, -1)
            _text(p, name, x + 23 * u, y + 26 * u, 0.50 * u)
        s = st["spot"]
        _text(p, "Ball now", pad, y + 64 * u, 0.50 * u, GREY)
        if s is None:
            _text(p, "not found", pad, y + 90 * u, 0.62 * u)
        else:
            _text(p, s["label"], pad, y + 90 * u, 0.62 * u, COL_LABEL[s["label"]], 2)
            _text(p, f"{s['dist']:.0f} yd, {s['off']:.0f} deg off centre", pad + 165 * u, y + 90 * u, 0.55 * u)
    if call:
        _call_card(p, call, pad, int(72 * u) + size + int(118 * u), u)
    return p


def _call_card(p, call, x, y, u):
    cv2.line(p, (x, y), (p.shape[1] - x, y), GREY, 1)
    _text(p, "Call credibility", x, y + 38 * u, 0.70 * u)
    _text(p, f"{call['credibility']} / 100", x + 220 * u, y + 40 * u, 0.95 * u, COL_REF, 2)
    los = call["line_of_sight"]
    clear = "outside view" if los == NOT_IN_VIEW else f"{los}, {call['clear_pct']}% clear"
    for i, (name, value, note, col) in enumerate([
            ("Angle of view", f"{call['angle_score']}", f"{call['angle_off_deg']} deg off centre", COL_SPOT),
            ("Proximity", f"{call['proximity_score']}", f"{call['distance_yd']:.0f} yd away", COL_SPOT),
            ("Line of sight", "", clear, COL_LABEL[los])]):
        yy = y + (76 + 30 * i) * u
        _text(p, name, x, yy, 0.55 * u, GREY)
        _text(p, value, x + 150 * u, yy, 0.55 * u, thick=2)
        _text(p, note, x + 200 * u, yy, 0.55 * u, col)


def draw_frame(img, st, cfg, call=None):
    """Annotated copy of one frame with the side panel. st: pipeline.view_state(...) or None."""
    if st is not None:
        _overlay_on_pitch(img, st, cfg)
        for p in st["players"]:
            x1, y1, x2, y2 = [int(v) for v in p["box"]]
            w = max(x2 - x1, 8)
            cv2.ellipse(img, ((x1 + x2) // 2, y2), (int(w * 0.7), max(int(w * 0.25), 3)), 0, 0, 360,
                        COL_LABEL[p["label"]], 3, cv2.LINE_AA)
        x1, y1, x2, y2 = [int(v) for v in st["ref_box"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), COL_REF, 2, cv2.LINE_AA)
        _text(img, "REF", x1, y1 - 6, 0.6, COL_REF, 2)
        if st["spot"]:
            cv2.circle(img, tuple(int(v) for v in st["spot"]["px"]), 11, COL_SPOT, 2, cv2.LINE_AA)
    H, W = img.shape[:2]
    w, h = frame_size(W, H)
    return np.hstack([img[:h], _panel(st, cfg, call, w - W, h)])
