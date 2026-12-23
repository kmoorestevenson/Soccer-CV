"""Draws every official's view cone on the pitch and a side panel with the top-down map and the call card.

Each official has one colour everywhere: ground they can see is a light wash of it, ground hidden from them is dark with
stripes of it.
"""
from __future__ import annotations

import cv2
import numpy as np

from .visibility import BLOCKED, HIDDEN, NOT_IN_VIEW, OUTSIDE, PARTLY, SEEN, VISIBLE, classify

# BGR
COL_OFFICIAL = {"REF": (255, 200, 40), "AR1": (40, 150, 255), "AR2": (235, 90, 200)}
NAMES = {"REF": "Referee", "AR1": "Assistant 1", "AR2": "Assistant 2"}
COL_LABEL = {SEEN: (120, 230, 120), PARTLY: (0, 215, 255), HIDDEN: (60, 60, 240), NOT_IN_VIEW: (170, 170, 170)}
COL_SPOT, COL_OFF, COL_PLAYER = (255, 255, 255), (92, 92, 92), (225, 225, 225)
COL_THIRD = (150, 255, 255)
PANEL, GREY = (32, 32, 32), (175, 175, 175)
FONT = cv2.FONT_HERSHEY_SIMPLEX
STEP = 4  # the on-pitch overlay is worked out on every 4th pixel


def _text(img, s, x, y, scale, col=(255, 255, 255), thick=1):
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, col, thick, cv2.LINE_AA)


def _tint(img, cls, col, alpha):
    """Wash the visible ground with col; darken the blocked ground and stripe it with col. In place."""
    layer, mask = img.copy(), cls != OUTSIDE
    layer[cls == VISIBLE] = col
    layer[cls == BLOCKED] = (20, 20, 20)
    img[mask] = cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)[mask]
    yy, xx = np.ogrid[:cls.shape[0], :cls.shape[1]]
    img[(cls == BLOCKED) & ((xx + yy) % 12 < 3)] = col
    edge, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, edge, -1, col, 2, cv2.LINE_AA)  # keeps the cones apart where they overlap


def _overlay_on_pitch(img, st, cfg):
    H, W = img.shape[:2]
    gm = st["gm"]
    y, x = np.mgrid[STEP // 2:H:STEP, STEP // 2:W:STEP].astype(float)
    ok = gm.k * (y - gm.y0) > 4
    X, Z = gm.to_ground(x, y)
    for name, v in reversed(st["officials"].items()):  # the referee on top
        cls = classify(v["ref"], v["facing"], v["people"], X, Z, cfg)
        cls[~ok] = OUTSIDE
        _tint(img, cv2.resize(cls, (W, H), interpolation=cv2.INTER_NEAREST), COL_OFFICIAL[name], 0.32)


def _main(st):
    """The view the map is centred on and the ball line is about: the referee, else the first assistant."""
    name = next(n for n in COL_OFFICIAL if n in st["officials"])
    return name, st["officials"][name]


def _map(st, cfg, size):
    """Top-down map, same way up as the video: away from the camera is up."""
    m = np.full((size, size, 3), (52, 74, 46), np.uint8)
    gm, (rx, rz), R = st["gm"], _main(st)[1]["ref"], cfg.range_yd
    s = size / (2 * R)
    py, px = np.mgrid[:size, :size].astype(float)
    X, Z = rx + (px - size / 2) / s, rz - (py - size / 2) / s
    # ground the camera does not show: nothing is known about who is there
    u, v = gm.from_ground(X, Z)
    off = (Z < 0.5) | (u < 0) | (u >= 2 * gm.cx) | (v >= gm.H) | (v < 0)
    m[off] = (44, 44, 44)
    for name, o in reversed(st["officials"].items()):
        cls = classify(o["ref"], o["facing"], o["people"], X, Z, cfg)
        m[off & (cls != OUTSIDE)] = COL_OFF
        _tint(m, np.where(off, OUTSIDE, cls).astype(np.uint8), COL_OFFICIAL[name], 0.55)

    def at(q):
        return int(size / 2 + (q[0] - rx) * s), int(size / 2 - (q[1] - rz) * s)

    for r in (10, 20, 30):
        cv2.circle(m, (size // 2, size // 2), int(r * s), (120, 130, 120), 1, cv2.LINE_AA)
        _text(m, f"{r}", size / 2 + 3, size / 2 + r * s - 3, 0.38, (180, 190, 180))
    for line in st["thirds"]:
        cv2.polylines(m, [np.array([at(q) for q in line], np.int32)], False, COL_THIRD, 2, cv2.LINE_AA)
    main = _main(st)[1]
    for p in main["players"]:
        cv2.circle(m, at(p["pos"]), 5, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(m, at(p["pos"]), 4, COL_PLAYER, -1, cv2.LINE_AA)
    if main["spot"]:
        cv2.drawMarker(m, at(main["spot"]["pos"]), COL_SPOT, cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA)
    for name, o in st["officials"].items():
        c, col = at(o["ref"]), COL_OFFICIAL[name]
        tip = (int(c[0] + 22 * o["facing"][0]), int(c[1] - 22 * o["facing"][1]))
        for colour, extra in (((20, 20, 20), 3), (col, 0)):
            cv2.arrowedLine(m, c, tip, colour, 3 + extra, cv2.LINE_AA, tipLength=0.4)
            cv2.circle(m, c, 7 + extra // 2, colour, -1, cv2.LINE_AA)
    return m


def frame_size(W, H):
    """Size of the annotated picture: the video plus a side panel (even numbers, as H.264 needs)."""
    return (W + max(int(0.40 * H), 240) + 1) // 2 * 2, H // 2 * 2


def _swatch(p, x, y, u, col, striped):
    w = int(24 * u)
    box = p[int(y):int(y) + int(16 * u), int(x):int(x) + w]
    box[:] = (26, 26, 26) if striped else col
    if striped:
        yy, xx = np.ogrid[:box.shape[0], :box.shape[1]]
        box[(xx + yy) % 8 < 3] = col


def _panel(st, cfg, call, w, h):
    """Side panel: map, one legend row per official, the ball right now, and the call card."""
    p = np.full((h, w, 3), PANEL, np.uint8)
    u = w / 430  # text scale
    pad = int(14 * u)
    size = w - 2 * pad
    _text(p, "Officials' view from above", pad, 34 * u, 0.70 * u)
    _text(p, "Rings every 10 yards. Yellow: thirds of the pitch", pad, 58 * u, 0.48 * u, GREY)
    y = int(72 * u)
    if st is None:
        _text(p, "Referee or facing not found", pad, y + 30 * u, 0.6 * u, GREY)
    else:
        p[y:y + size, pad:pad + size] = _map(st, cfg, size)
    y += size + int(24 * u)
    _text(p, "Can see", pad + 150 * u, y, 0.48 * u, GREY)
    _text(p, "Blocked", pad + 230 * u, y, 0.48 * u, GREY)
    _text(p, "Off camera", pad + 310 * u, y, 0.48 * u, GREY)
    for name, col in COL_OFFICIAL.items():
        y += int(28 * u)
        here = st is not None and name in st["officials"]
        _text(p, NAMES[name], pad, y, 0.55 * u, col if here else (95, 95, 95), 2 if here else 1)
        if here:
            _swatch(p, pad + 162 * u, y - 14 * u, u, col, False)
            _swatch(p, pad + 242 * u, y - 14 * u, u, col, True)
            _swatch(p, pad + 330 * u, y - 14 * u, u, COL_OFF, False)
        else:
            _text(p, "not shown", pad + 162 * u, y, 0.48 * u, (95, 95, 95))
    y += int(34 * u)
    if st is not None and "REF" in st["officials"]:
        s = st["officials"]["REF"]["spot"]
        _text(p, "Marked incident for the referee" if st["marked"] else "Ball for the referee", pad, y, 0.50 * u, GREY)
        if s is None:
            _text(p, "ball not found", pad, y + 26 * u, 0.62 * u)
        else:
            _text(p, s["label"], pad, y + 26 * u, 0.62 * u, COL_LABEL[s["label"]], 2)
            _text(p, f"{s['dist']:.0f} yd, {s['off']:.0f} deg off centre", pad + 165 * u, y + 26 * u, 0.55 * u)
    if call:
        _call_card(p, call, pad, y + int(46 * u), u)
    return p


def _call_card(p, call, x, y, u):
    cv2.line(p, (x, y), (p.shape[1] - x, y), GREY, 1)
    _text(p, "Call credibility", x, y + 38 * u, 0.70 * u)
    _text(p, f"{call['credibility']} / 100", x + 220 * u, y + 40 * u, 0.95 * u, COL_OFFICIAL["REF"], 2)
    los = call["line_of_sight"]
    clear = "outside view" if los == NOT_IN_VIEW else f"{los}, {call['clear_pct']}%"
    marked = call["incident"] == "marked"
    for i, (name, value, note, col) in enumerate([
            ("Incident", "", "marked by hand" if marked else "assumed at the ball", COL_SPOT if marked else COL_LABEL[PARTLY]),
            ("Angle of view", f"{call['angle_score']}", f"{call['angle_off_deg']} deg off centre", COL_SPOT),
            ("Proximity", f"{call['proximity_score']}", f"{call['distance_yd']:.0f} yd away", COL_SPOT),
            ("  third", "", call["third"] or "not known", COL_SPOT),
            ("  attack", "", f"towards the {call['attack']}" if call["attack"] else "not known", COL_SPOT),
            ("Line of sight", f"x{call['sight_factor']:.2f}", clear, COL_LABEL[los])]):
        yy = y + (76 + 29 * i) * u
        _text(p, name, x, yy, 0.55 * u, GREY)
        _text(p, value, x + 150 * u, yy, 0.55 * u, thick=2)
        _text(p, note, x + 205 * u, yy, 0.52 * u, col)


def draw_frame(img, st, cfg, call=None, tag=None):
    """Annotated copy of one frame with the side panel. st: pipeline.view_state(...) or None. tag: shown in the corner, e.g. whistle."""
    if st is not None:
        _overlay_on_pitch(img, st, cfg)
        for line in st["thirds"]:
            line = line[line[:, 1] > 6]
            u, v = st["gm"].from_ground(line[:, 0], line[:, 1])
            for k in range(0, len(line) - 1, 2):  # dashed: these lines are not painted on the pitch
                cv2.line(img, (int(u[k]), int(v[k])), (int(u[k + 1]), int(v[k + 1])), COL_THIRD, 3, cv2.LINE_AA)
        for name, v in st["officials"].items():
            col = COL_OFFICIAL[name]
            x1, y1, x2, y2 = [int(c) for c in v["box"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(name, FONT, 0.6, 2)
            cv2.rectangle(img, (x1 - 1, y1 - th - 8), (x1 + tw + 5, y1), col, -1)
            _text(img, name, x1 + 2, y1 - 5, 0.6, (0, 0, 0), 2)
        spot = _main(st)[1]["spot"]
        if spot:
            cv2.circle(img, tuple(int(c) for c in spot["px"]), 11, COL_SPOT, 2, cv2.LINE_AA)
    H, W = img.shape[:2]
    if tag:
        s = H / 1080
        (tw, th), _ = cv2.getTextSize(tag.upper(), FONT, 1.2 * s, 2)
        cv2.rectangle(img, (int(24 * s), int(24 * s)), (int(56 * s) + tw, int(56 * s) + th), COL_LABEL[PARTLY], -1)
        _text(img, tag.upper(), 40 * s, 40 * s + th, 1.2 * s, (0, 0, 0), 2)
    w, h = frame_size(W, H)
    return np.hstack([img[:h], _panel(st, cfg, call, w - W, h)])
