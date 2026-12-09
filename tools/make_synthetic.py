"""Synthetic halfline-camera match clip with exact ground truth.

Pinhole camera 5 m high, 4 m behind the near touchline at the halfway line, panning (yaw) to follow the ball
(VEO/HUDL style). 22 players + referee + ball simulated in metres; GT written next to the video.

usage: python make_synthetic.py out.mp4 [frames=450]
"""
import json
import math
import sys

import cv2
import numpy as np

W, H, FPS = 1280, 720, 30
HFOV = 70.0
F = (W / 2) / math.tan(math.radians(HFOV) / 2)
CAM = np.array([0.0, 5.0, -4.0])
PITCH_DEG = 9.0
PH = 1.78
rng = np.random.default_rng(7)


def project(P, yaw):
    """P: (N,3) world (x right, y up, z away). Returns u, v, zc."""
    P = np.atleast_2d(P) - CAM
    fwd = np.array([math.sin(yaw), 0, math.cos(yaw)])
    right = np.array([math.cos(yaw), 0, -math.sin(yaw)])
    up = np.array([0, 1.0, 0])
    ph = math.radians(PITCH_DEG)
    fwd2 = math.cos(ph) * fwd - math.sin(ph) * up
    up2 = math.sin(ph) * fwd + math.cos(ph) * up
    xc, yc, zc = P @ right, P @ up2, P @ fwd2
    zs = np.where(zc > 0.3, zc, np.nan)
    return W / 2 + F * xc / zs, H / 2 - F * yc / zs, zc


def poly(img, pts3, yaw, color):
    u, v, zc = project(np.array(pts3), yaw)
    if (zc < 0.5).any():
        return
    cv2.fillConvexPoly(img, np.stack([u, v], 1).astype(np.int32), color, cv2.LINE_AA)


def line3(img, a, b, yaw, color=(255, 255, 255), th=2):
    t = np.linspace(0, 1, max(int(np.linalg.norm(np.array(b) - np.array(a))), 2))[:, None]
    P = np.array(a)[None] * (1 - t) + np.array(b)[None] * t
    u, v, zc = project(P, yaw)
    ok = zc > 0.5
    pts = np.stack([u, v], 1)[ok]
    if len(pts) > 1:
        cv2.polylines(img, [pts.astype(np.int32)], False, color, th, cv2.LINE_AA)


# ------------------------------------------------------------ static scenery (world fixed)
GRASS_PTS = np.stack([rng.uniform(-60, 60, 5000), np.zeros(5000), rng.uniform(-2, 72, 5000)], 1)
GRASS_COL = rng.integers(-18, 18, 5000)
CROWD = np.stack([rng.uniform(-80, 80, 6000), rng.uniform(1, 14, 6000), np.full(6000, 80.0) + rng.uniform(0, 10, 6000)], 1)
CROWD_COL = rng.integers(40, 230, (6000, 3))
BOARD_COL = [tuple(int(c) for c in rng.choice([40, 80, 140, 200], 3)) for _ in range(120)]


def draw_scene(yaw):
    img = np.full((H, W, 3), (150, 140, 135), np.uint8)
    u, v, zc = project(CROWD, yaw)
    ok = (zc > 1) & (u >= 0) & (u < W - 3) & (v >= 0) & (v < H - 3)
    for uu, vv, c in zip(u[ok], v[ok], CROWD_COL[ok]):
        cv2.rectangle(img, (int(uu), int(vv)), (int(uu) + 2, int(vv) + 2), tuple(int(x) for x in c), -1)
    # ad boards
    for i, x in enumerate(range(-72, 72, 3)):
        poly(img, [(x, 0, 74), (x + 3, 0, 74), (x + 3, 1.2, 74), (x, 1.2, 74)], yaw, BOARD_COL[i % len(BOARD_COL)])
    # pitch cells with mowing stripes
    for xi in range(-60, 60, 4):
        for zi in range(-4, 72, 4):
            stripe = (xi // 8) % 2
            col = (50, 150, 45) if stripe else (45, 135, 40)
            poly(img, [(xi, 0, zi), (xi + 4, 0, zi), (xi + 4, 0, zi + 4), (xi, 0, zi + 4)], yaw, col)
    u, v, zc = project(GRASS_PTS, yaw)
    ok = (zc > 1) & (u >= 0) & (u < W - 2) & (v >= 0) & (v < H - 2)
    for uu, vv, d in zip(u[ok], v[ok], GRASS_COL[ok]):
        c = img[int(vv), int(uu)].astype(int) + d
        cv2.circle(img, (int(uu), int(vv)), 1, tuple(int(np.clip(x, 0, 255)) for x in c), -1)
    # markings
    L, Wd = 52.5, 68
    for a, b in [((-L, 0, 0), (L, 0, 0)), ((L, 0, 0), (L, 0, Wd)), ((L, 0, Wd), (-L, 0, Wd)), ((-L, 0, Wd), (-L, 0, 0)),
                 ((0, 0, 0), (0, 0, Wd))]:
        line3(img, a, b, yaw)
    for sgn in (-1, 1):
        x0 = sgn * L
        x1 = x0 - sgn * 16.5
        for a, b in [((x0, 0, 13.85), (x1, 0, 13.85)), ((x1, 0, 13.85), (x1, 0, 54.15)), ((x1, 0, 54.15), (x0, 0, 54.15))]:
            line3(img, a, b, yaw)
    t = np.linspace(0, 2 * math.pi, 90)
    ring = np.stack([9.15 * np.cos(t), np.zeros_like(t), 34 + 9.15 * np.sin(t)], 1)
    u, v, zc = project(ring, yaw)
    ok = zc > 0.5
    if ok.sum() > 2:
        cv2.polylines(img, [np.stack([u, v], 1)[ok].astype(np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def draw_person(img, x, z, yaw, color, skin=(150, 180, 220)):
    uu, vv = project(np.array([[x, 0, z], [x, PH, z]]), yaw)[:2]
    u0, u1 = uu[0], uu[1]
    v0, v1 = vv[0], vv[1]
    hgt = abs(v0 - v1)
    if not np.isfinite([u0, v0, u1, v1]).all() or hgt < 6:
        return
    cx = (u0 + u1) / 2
    hw = max(0.15 * hgt, 2.0)
    r = max(0.11 * hgt, 1.5)
    top = min(v0, v1)
    bot = max(v0, v1)
    cv2.rectangle(img, (int(cx - hw), int(top + 1.6 * r)), (int(cx + hw), int(bot)), color, -1, cv2.LINE_AA)
    cv2.circle(img, (int(cx), int(top + r)), int(round(r)), skin, -1, cv2.LINE_AA)
    cv2.rectangle(img, (int(cx - 0.5 * r), int(top + 1.5 * r)), (int(cx + 0.5 * r), int(top + 1.8 * r)), skin, -1)


# ------------------------------------------------------------ simulation
TEAM_COL = [(40, 40, 220), (220, 70, 30), (20, 20, 20)]  # red, blue, referee black (BGR)
FORM = [(-0.9, .5), (-.65, .15), (-.65, .38), (-.65, .62), (-.65, .85), (-.3, .15), (-.3, .38), (-.3, .62), (-.3, .85), (.05, .35), (.05, .65)]


def simulate(n):
    pos, home, team = [], [], []
    for t in range(2):
        for fx, fz in FORM:
            x = (fx if t == 0 else -fx) * 52.5 * 0.9
            z = 6 + fz * 56
            pos.append([x, z]); home.append([x, z]); team.append(t)
    pos, home, team = np.array(pos, float), np.array(home, float), np.array(team)
    ref = np.array([0.0, 30.0])
    ball = pos[9].copy()
    carrier, target, hold_until = 9, None, 0
    GT = []
    cam_yaw = 0.0
    for f in range(n):
        # ball logic
        if target is None:
            ball = pos[carrier] + np.array([0.6 * (1 if team[carrier] == 0 else -1), 0.0])
            if f >= hold_until:
                mates = [i for i in range(22) if team[i] == team[carrier] and i != carrier]
                d = [np.linalg.norm(pos[i] - pos[carrier]) for i in mates]
                cand = [m for m, dd in zip(mates, d) if 8 < dd < 28]
                target = int(rng.choice(cand))
        else:
            dirv = pos[target] - ball
            dist = np.linalg.norm(dirv)
            step = 14.0 / FPS
            if dist <= step + 0.7:
                carrier, target, hold_until = target, None, f + int(rng.integers(45, 100))
            else:
                ball = ball + dirv / dist * step
        # players
        for i in range(22):
            attract = 0.45 if team[i] == team[carrier] else 0.6
            goal = 52.5 * (1 if team[i] == 0 else -1) * -1
            tgt = home[i] + attract * (ball - home[i]) * np.array([0.8, 0.5])
            if i == carrier and target is None:
                tgt = pos[i] + np.array([goal * 0.05, 0.0]) + rng.normal(0, 1.5, 2)
            elif team[i] != team[carrier]:
                # nearest 2 opponents press the ball carrier/ball
                dists = [np.linalg.norm(pos[j] - ball) for j in range(22) if team[j] != team[carrier]]
                if np.linalg.norm(pos[i] - ball) <= sorted(dists)[1]:
                    tgt = ball + rng.normal(0, 2.0, 2)
            dv = tgt - pos[i]
            n_ = np.linalg.norm(dv)
            sp = min(n_ * 0.5, 5.5) / FPS
            pos[i] += dv / (n_ + 1e-6) * sp + rng.normal(0, 0.02, 2)
            pos[i, 0] = np.clip(pos[i, 0], -50, 50); pos[i, 1] = np.clip(pos[i, 1], 3, 65)
        ref += np.clip(ball * np.array([0.5, 0.0]) + np.array([0, 30.0]) - ref, -4 / FPS, 4 / FPS)
        ball[1] = np.clip(ball[1], 3, 65)
        # camera follows ball with lag
        tgt_yaw = math.atan2(ball[0] - CAM[0], ball[1] - CAM[2])
        cam_yaw += 0.07 * (tgt_yaw - cam_yaw)
        GT.append({"yaw": cam_yaw, "ball": ball.copy(), "pos": pos.copy(), "ref": ref.copy()})
    return GT, team


def main():
    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 450
    GT, team = simulate(n)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    gt_out = []
    for f, g in enumerate(GT):
        yaw = g["yaw"]
        img = draw_scene(yaw)
        everyone = [(g["pos"][i], TEAM_COL[team[i]], i) for i in range(22)] + [(g["ref"], TEAM_COL[2], 22)]
        everyone.sort(key=lambda e: -e[0][1])  # far first
        recs = []
        for p, col, i in everyone:
            draw_person(img, p[0], p[1], yaw, col)
            uu, vv = project(np.array([[p[0], 0, p[1]], [p[0], PH, p[1]]]), yaw)[:2]
            u0, u1, v0, v1 = uu[0], uu[1], vv[0], vv[1]
            recs.append({"id": i, "team": int(team[i]) if i < 22 else 2, "X": float(p[0]), "Z": float(p[1]),
                         "foot": [float(u0), float(v0)], "head": [float(u1), float(v1)]})
        b = g["ball"]
        (bu,), (bv,), bz = project(np.array([[b[0], 0.11, b[1]]]), yaw)
        r = max(int(round(0.11 * F / bz[0])), 3)
        cv2.circle(img, (int(bu), int(bv)), r, (255, 255, 255), -1, cv2.LINE_AA)
        vw.write(img)
        gt_out.append({"f": f, "yaw": yaw, "ball": {"X": float(b[0]), "Z": float(b[1]), "uv": [float(bu), float(bv)]}, "players": recs})
    vw.release()
    json.dump({"W": W, "H": H, "fps": FPS, "hfov": HFOV, "frames": gt_out}, open(out + ".gt.json", "w"))
    print("wrote", out, len(gt_out), "frames")


if __name__ == "__main__":
    main()
