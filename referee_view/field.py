"""Where on the pitch things are: the halfway line, the thirds, who attacks which way, and defensive pressure.

VEO / Hudl cameras stand by the halfway line, so the halfway line is the one white line that runs straight away from the
camera, with the centre circle on it. Finding it once in a clip is enough: the measured pan carries it to every frame.
Pitch coordinates are yards: x to the right of the halfway line, y away from the camera.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from soccer_active_play.pipeline import open_video

ATTACKING, MIDDLE, DEFENSIVE = "attacking third", "middle third", "defensive third"
CIRCLE_YD = 10.0
MIN_LINE, MIN_CIRCLE = 0.45, 0.35   # share of the line / circle that has to look like white paint
POSSESSION_YD = 4.0                 # the ball belongs to the nearest player within this distance
DUEL_YD = 1.5                       # both teams this equally near: nobody clearly has it
RUN_YD = 12.0                       # a ball that moved this far shows which way the team on it attacks
PRESSURE_YD = 6.0                   # defenders nearer to the ball than this apply pressure


# ------------------------------------------------------------------ halfway line
def paint_mask(img):
    """White pitch markings: narrow, brighter than the grass on both sides, and colourless."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    size = max(img.shape[0] // 40, 9) | 1
    bright = cv2.morphologyEx(lab[..., 0], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    # grass is green (low a); paint is clearly less green than the ground around it, purple lines are far from grey
    a, b = lab[..., 1].astype(int) - 128, lab[..., 2].astype(int) - 128
    mask = (bright > 18) & (np.abs(a) < 18) & (np.abs(b) < 25)
    return cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))


def _hits(mask, gm, pan, x, y):
    """(painted, visible) for world points given in yards right of / away from the camera at pan 0."""
    X, Z = x * math.cos(pan) - y * math.sin(pan), x * math.sin(pan) + y * math.cos(pan)
    u, v = gm.from_ground(X, Z)
    H, W = mask.shape
    seen = (Z > 3) & (u >= 8) & (u < W - 8) & (v >= 8) & (v < 0.95 * H)
    out = np.zeros(X.shape, bool)
    out[seen] = mask[v[seen].astype(int), u[seen].astype(int)] > 0
    return out, seen


def _marking_score(views, on, beside, need):
    """Share (0..1) of the points `on` that are painted while the points `beside` them are plain grass.

    The second part keeps out benches, walls and noise, where everything counts as bright. The mean is over the better
    half of the pictures, because the horizon is a few pixels off in some.
    """
    shares = []
    for mask, gm, pan in views:
        h, v = _hits(mask, gm, pan, *on)
        if v.sum() < need:
            continue
        for side in beside:
            h = h & ~_hits(mask, gm, pan, *side)[0]
        shares.append(h.sum() / v.sum())
    return float(np.mean(sorted(shares)[len(shares) // 2:])) if shares else 0.0


def find_halfway(video, frames, ground_of, step):
    """{'angle', 'offset', 'centre'} of the halfway line, or None.

    angle: direction of the line at pan 0; offset: yards the camera stands to the left of it; centre: yards from the
    camera to the centre spot.
    """
    cap, *_ = open_video(video)
    views = []
    for i, rec in enumerate(frames):
        if not cap.grab():
            break
        gm = ground_of(rec) if i % step == 0 else None
        if gm is not None:
            mask = paint_mask(cap.retrieve()[1])
            for p in rec["players"]:  # white shirts and socks are not paint
                x1, y1, x2, y2 = [int(v) for v in p[1:5]]
                mask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 0
            views.append((mask, gm, rec["pan"]))
    cap.release()
    if not views:
        return None
    s = np.arange(10.0, 48.0, 0.5)
    ring = np.radians(np.arange(0, 360, 4))
    wide = [(cv2.dilate(m, np.ones((1, 15), np.uint8)), gm, pan) for m, gm, pan in views[::2]]

    def line_score(angle, offset, among=views):
        def at(o):
            return o * math.cos(angle) + s * math.sin(angle), -o * math.sin(angle) + s * math.cos(angle)
        return _marking_score(among, at(offset), (at(offset - 1.5), at(offset + 1.5)), 40)

    def circle_score(angle, offset, centre):
        cx = offset * math.cos(angle) + centre * math.sin(angle)
        cy = -offset * math.sin(angle) + centre * math.cos(angle)

        def at(r):
            return cx + r * np.cos(ring), cy + r * np.sin(ring)
        # the yard scale is a few percent off
        return max(_marking_score(views, at(r), (at(r - 2), at(r + 2)), 30) for r in np.arange(9.0, 11.6, 0.25))

    def refine(score, start, steps):
        best = (score(*start), *start)
        for scale in (1.0, 0.4, 0.15):
            around = [best[1:]]
            for i, step in enumerate(steps):
                around = [q[:i] + (q[i] + k * step * scale,) + q[i + 1:] for q in around for k in (-2, -1, 0, 1, 2)]
            best = max((score(*q), *q) for q in around)
        return best

    pans = [v[2] for v in views]
    coarse = sorted(((line_score(a, o, wide), float(a), float(o))
                     for a in np.arange(min(pans) - 0.7, max(pans) + 0.7, math.radians(0.75))
                     for o in np.arange(-6.0, 6.1, 1.5)), reverse=True)
    best, tried = None, []
    for _, a, o in coarse:
        if any(abs(a - x) < 0.05 for x in tried):
            continue
        tried.append(a)
        line, a, o = refine(line_score, (a, o), (math.radians(0.3), 0.4))
        if line >= MIN_LINE:
            circle, centre = max((circle_score(a, o, c), float(c)) for c in np.arange(26.0, 52.0, 0.5))
            if circle >= MIN_CIRCLE and (best is None or line + circle > best["line"] + best["circle"]):
                best = {"angle": round(a, 5), "offset": round(o, 2), "centre": centre, "line": round(line, 2),
                        "circle": round(circle, 2)}
        if len(tried) == 5:
            break
    return best


# ------------------------------------------------------------------ thirds
def pitch_x(meta, rec, ground):
    """Yards to the right of the halfway line of a ground point (X, Z) of this frame. None when no line was found."""
    line = meta.get("halfway")
    if not line:
        return None
    a = rec["pan"] - line["angle"]
    return float(ground[0] * math.cos(a) + ground[1] * math.sin(a) - line["offset"])


def third_lines(meta, rec, pitch_length):
    """The two lines between the thirds, as arrays of ground points (X, Z) of this frame."""
    line = meta.get("halfway")
    if not line:
        return []
    a = rec["pan"] - line["angle"]
    along = np.arange(4.0, 2 * line["centre"] - 4.0, 1.0)  # near to far touchline, the centre spot being half way
    out = []
    for x in (-pitch_length / 6, pitch_length / 6):
        x += line["offset"]
        out.append(np.stack([x * math.cos(a) - along * math.sin(a), x * math.sin(a) + along * math.cos(a)], 1))
    return out


def third_of(x, attack, pitch_length):
    """Third of the pitch for the team attacking towards `attack` (+1 right, -1 left, None unknown)."""
    if abs(x) <= pitch_length / 6:
        return MIDDLE
    if attack is None:
        return None
    ahead = x * attack
    return ATTACKING if ahead > 0 else DEFENSIVE


def right_hand_team(meta, frames, ground_of):
    """Team (0 / 1) that defends the right-hand goal: the one whose outfield players stand further right. None if unclear."""
    gaps = []
    for rec in frames:
        gm = ground_of(rec)
        if gm is None or not meta.get("halfway"):
            continue
        xs = {0: [], 1: []}
        for p in rec["players"]:
            if p[5] == "player" and p[6] in xs:
                xs[p[6]].append(pitch_x(meta, rec, gm.to_ground((p[1] + p[3]) / 2, p[4])))
        if min(len(xs[0]), len(xs[1])) >= 3:
            gaps.append(np.mean(xs[1]) - np.mean(xs[0]))
    if len(gaps) < 10 or abs(np.median(gaps)) < 1.5:
        return None
    return int(np.median(gaps) > 0)


# ------------------------------------------------------------------ possession and pressure
def team_on_ball(players, ball):
    """Team clearly nearest to the ball; None when nobody is near or it is a duel. players: [(position, role, team)]."""
    d = [min((math.dist(pos, ball) for pos, role, t in players if role == "player" and t == team), default=np.inf)
         for team in (0, 1)]
    if min(d) > POSSESSION_YD or abs(d[0] - d[1]) < DUEL_YD:
        return None
    return int(d[1] < d[0])


def ball_run(xs):
    """Way the ball travelled over a few seconds of pitch x values: +1 right, -1 left, None when it stayed around."""
    if len(xs) < 10:
        return None
    n = max(len(xs) // 5, 3)
    run = np.median(xs[-n:]) - np.median(xs[:n])
    return None if abs(run) < RUN_YD else 1 if run > 0 else -1


def pressure_on(players, ball, attackers):
    """Defensive pressure on the ball, 0 (none) to 1: every defender within PRESSURE_YD adds more the closer they are."""
    total = sum(max(0.0, 1 - math.dist(pos, ball) / PRESSURE_YD) for pos, role, team in players
                if role == "player" and team == 1 - attackers)
    return min(total, 1.0)


def pressure_label(p):
    return "high" if p >= 0.6 else "medium" if p >= 0.25 else "low"
