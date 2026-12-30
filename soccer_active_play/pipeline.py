"""analyze (slow, once) -> analysis file;  render / preview / export (fast, any radius)."""
from __future__ import annotations

import csv
import gzip
import json
import shutil
import subprocess
import sys
import time
from collections import defaultdict, deque

import cv2
import numpy as np

from .active_play import ActivePlayConfig, ActivePlayEngine
from .camera import CameraMotion, apply
from .detectors import BALL, REFEREE
from .ground import GroundModel
from .tracking import BallTracker, PlayerTracker, RoleClassifier

# BGR
COL_ACTIVE = (0, 140, 255)
COL_TEAM = [(255, 170, 60), (180, 105, 255)]
COL_NEUTRAL = (210, 210, 210)
COL_REF = (0, 235, 255)
COL_BALL = (0, 0, 255)


# ------------------------------------------------------------------ progress
class Progress:
    """Console progress bar with fps + ETA. On non-TTY stderr (logs/CI) prints a line every 10%."""

    def __init__(self, total, label, width=28, quiet=False):
        self.total, self.label, self.width, self.quiet = total, label, width, quiet
        self.t0 = time.time()
        self.tty = sys.stderr.isatty()
        self.last_decile = -1

    def update(self, done):
        if self.quiet:
            return
        el = max(time.time() - self.t0, 1e-6)
        fps = done / el
        if not self.total:
            if self.tty:
                sys.stderr.write(f"\r{self.label} {done} frames ({fps:.1f} fps)")
            return
        frac = min(done / self.total, 1.0)
        eta = (self.total - done) / fps if fps > 0 else 0
        if self.tty:
            fill = int(self.width * frac)
            sys.stderr.write(f"\r{self.label} [{'#' * fill}{'-' * (self.width - fill)}] {100 * frac:5.1f}% "
                             f"{done}/{self.total} {fps:5.1f} fps ETA {int(eta // 60)}:{int(eta % 60):02d} ")
        elif int(frac * 10) > self.last_decile:
            self.last_decile = int(frac * 10)
            sys.stderr.write(f"{self.label} {100 * frac:.0f}% ({done}/{self.total})\n")
        sys.stderr.flush()

    def close(self):
        if not self.quiet:
            if self.tty:
                self.update(self.total or 0) if self.total else None
                sys.stderr.write("\n")
            sys.stderr.flush()


def draw_timeline(img, frac, h=6):
    """Thin playback progress bar along the bottom edge of the frame."""
    H, W = img.shape[:2]
    cv2.rectangle(img, (0, H - h), (W, H), (40, 40, 40), -1)
    cv2.rectangle(img, (0, H - h), (int(W * frac), H), COL_ACTIVE, -1)


# ------------------------------------------------------------------ analyze
class ScreenOverlayFilter:
    """Drops "balls" that are part of an on-screen overlay, such as the VEO watermark, whose round letter the model
    reads as a ball. An overlay is detected at the same pixel (within a few px) while the camera pans, so its position
    on the pitch keeps moving. A follow-cam keeps the real ball near the centre, but it drifts tens of px, and a ball
    that sits still on screen for long (a set piece) also sits still on the pitch. A spot is marked once >= min_frac of
    the last `window` frames had a ball within `tol` px of it while those hits are spread over > min_pitch_px on the
    pitch; balls within 2 * tol px of a marked spot are dropped from then on."""

    def __init__(self, window=150, min_frac=0.15, tol=4.0, min_pitch_px=80):
        self.window, self.min_hits, self.tol, self.min_pitch_px = window, int(window * min_frac), tol, min_pitch_px
        self.hist = deque()  # (frame index, screen x, screen y, pitch x, pitch y)
        self.bad = []        # marked screen spots

    def _is_bad(self, x, y):
        return any(abs(x - bx) <= 2 * self.tol and abs(y - by) <= 2 * self.tol for bx, by in self.bad)

    def update(self, i, balls, C):
        while self.hist and self.hist[0][0] <= i - self.window:
            self.hist.popleft()
        keep = []
        for d in balls:
            x, y = (d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2
            if self._is_bad(x, y):
                continue
            px, py = apply(C, [(x, y)])[0]
            self.hist.append((i, x, y, px, py))
            same = [(h[3], h[4]) for h in self.hist if abs(h[1] - x) <= self.tol and abs(h[2] - y) <= self.tol]
            if len(same) >= self.min_hits:
                xy = np.array(same)
                if np.ptp(xy[:, 0]) + np.ptp(xy[:, 1]) > self.min_pitch_px:
                    self.bad.append((round(x, 1), round(y, 1)))
                    continue
            keep.append(d)
        return keep


def open_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    return cap, cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


def analyze(video, detector, out_path, hfov=70.0, player_height_m=1.78, max_frames=None, quiet=False):
    cap, fps, W, H = open_video(video)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    cam, ptr, btr = CameraMotion(), PlayerTracker(), BallTracker()
    overlay = ScreenOverlayFilter()
    roles = RoleClassifier(trained_roles=getattr(detector, "has_referee", False))
    gm = GroundModel(W, H, hfov, player_height_m)
    total = min(n_total, max_frames) if (n_total and max_frames) else (max_frames or n_total)
    bar = Progress(total, "analyze", quiet=quiet)
    frames, prev_boxes, i = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        dets = detector.detect(frame)
        M, C, cam_ok = cam.update(frame, prev_boxes)
        vis = ptr.update([d for d in dets if d.label != BALL], M, frame)
        ball = btr.update(overlay.update(i, [d for d in dets if d.label == BALL], C), M, W)
        roles.update(i, ptr.tracks)
        pl = [t for t in vis if t.role == "player"]
        gm.update([t.foot[1] for t in pl], [t.h for t in pl])
        prev_boxes = [t.box for t in vis]
        frames.append({
            "f": i,
            "cam": [round(float(v), 4) for v in C[:2].ravel()],
            "cam_ok": bool(cam_ok),
            "gp": gm.params(),
            "players": [[t.id, *[round(float(v), 1) for v in t.box], t.role, t.team] for t in vis],
            "ball": None if ball is None else [round(ball["x"], 1), round(ball["y"], 1), ball["missed"]],
            # this frame's own referee boxes: a track keeps its voted role even after it swaps person (used by referee_view)
            "refs": [[*[round(float(v), 1) for v in d.box], round(float(d.score), 2)] for d in dets if d.label == REFEREE],
        })
        i += 1
        if i % 5 == 0 or i == total:
            bar.update(i)
    bar.update(i)
    bar.close()
    cap.release()
    meta = {"video": video, "fps": fps, "W": W, "H": H, "hfov": hfov, "player_height_m": player_height_m,
            "overlay_spots": overlay.bad}
    with gzip.open(out_path, "wt") as fh:
        json.dump({"meta": meta, "frames": frames}, fh)
    if not quiet:
        sys.stderr.write(f"analysis -> {out_path} ({len(frames)} frames)\n")
    return meta, frames


def load_analysis(path):
    with gzip.open(path, "rt") as fh:
        d = json.load(fh)
    return d["meta"], d["frames"]


# ------------------------------------------------------------------ rendering
class Renderer:
    def __init__(self, meta, cfg: ActivePlayConfig, trail_len=40, show_radius=True):
        self.meta, self.cfg = meta, cfg
        self.engine = ActivePlayEngine(cfg)
        self.trail_len, self.show_radius = trail_len, show_radius
        self.trails = defaultdict(lambda: deque(maxlen=trail_len))
        self.ball_trail = deque(maxlen=trail_len)

    def reset(self):
        self.engine = ActivePlayEngine(self.cfg)
        self.trails.clear()
        self.ball_trail.clear()

    def process(self, frame, rec):
        m = self.meta
        C = np.eye(3)
        C[:2] = np.array(rec["cam"]).reshape(2, 3)
        Cinv = np.linalg.inv(C)
        gm = GroundModel(m["W"], m["H"], m["hfov"], m["player_height_m"])
        if rec["gp"]:
            gm.k, gm.y0 = rec["gp"]
        players = [(p[0], p[1:5], p[5]) for p in rec["players"]]
        ball = rec["ball"]
        active, dists = self.engine.step(rec["f"], players, ball, gm)

        # trails live in pitch coordinates so they stay glued to the grass while the camera pans
        seen = set()
        for pid, box, role in players:
            self.trails[pid].append(apply(C, [((box[0] + box[2]) / 2, box[3])])[0])
            seen.add(pid)
        for pid in list(self.trails):
            if pid not in seen and len(self.trails[pid]) and rec["f"] % 60 == 0:
                del self.trails[pid]
        if ball is not None:
            self.ball_trail.append(apply(C, [(ball[0], ball[1])])[0])

        out = frame
        overlay = out.copy()
        # ground-plane radius around the ball
        if ball is not None and gm.ready and self.show_radius and ball[2] <= self.cfg.max_ball_gap:
            poly = gm.circle_px(ball[0], ball[1], self.cfg.radius_yd).astype(np.int32)
            cv2.fillPoly(overlay, [poly], (255, 255, 255))
            cv2.polylines(out, [poly], True, (255, 255, 255), 2, cv2.LINE_AA)
        # active-player ground ellipses
        for pid, box, role in players:
            fx, fy = int((box[0] + box[2]) / 2), int(box[3])
            w = max(int(box[2] - box[0]), 8)
            if pid in active:
                cv2.ellipse(overlay, (fx, fy), (int(w * 0.9), max(int(w * 0.35), 4)), 0, 0, 360, COL_ACTIVE, -1)
        cv2.addWeighted(overlay, 0.28, out, 0.72, 0, out)

        for pid, box, role in players:
            x1, y1, x2, y2 = [int(v) for v in box]
            fx, fy = (x1 + x2) // 2, y2
            w = max(x2 - x1, 8)
            if pid in active:
                cv2.ellipse(out, (fx, fy), (int(w * 0.9), max(int(w * 0.35), 4)), 0, 0, 360, COL_ACTIVE, 3, cv2.LINE_AA)
                cv2.rectangle(out, (x1, y1), (x2, y2), COL_ACTIVE, 2, cv2.LINE_AA)
                pts = np.array([apply(Cinv, [p])[0] for p in self.trails[pid]], np.int32)
                if len(pts) > 1:
                    cv2.polylines(out, [pts], False, COL_ACTIVE, 2, cv2.LINE_AA)
                label = f"{'GK ' if role == 'goalkeeper' else ''}#{pid} {active[pid]:.1f}yd"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), COL_ACTIVE, -1)
                cv2.putText(out, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            else:
                col = COL_REF if role == "referee" else COL_NEUTRAL
                cv2.rectangle(out, (x1, y1), (x2, y2), col, 1, cv2.LINE_AA)
                tag = {"referee": "REF", "goalkeeper": "GK"}.get(role)
                if tag:
                    cv2.putText(out, tag, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)

        if ball is not None:
            if len(self.ball_trail) > 1:
                pts = np.array([apply(Cinv, [p])[0] for p in self.ball_trail], np.int32)
                cv2.polylines(out, [pts], False, (0, 255, 255), 2, cv2.LINE_AA)
            bx, by = int(ball[0]), int(ball[1])
            if ball[2] == 0:
                cv2.circle(out, (bx, by), 9, COL_BALL, 2, cv2.LINE_AA)
                cv2.circle(out, (bx, by), 2, COL_BALL, -1, cv2.LINE_AA)
            else:  # predicted (not currently detected): dashed look
                for a in range(0, 360, 60):
                    cv2.ellipse(out, (bx, by), (9, 9), 0, a, a + 30, COL_BALL, 2, cv2.LINE_AA)

        status = "no ball" if ball is None else ("ball: predicted" if ball[2] else "ball: detected")
        hud = f"Active play radius {self.cfg.radius_yd:.1f} yd | active: {len(active)} | {status} | frame {rec['f']}"
        (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (8, 8), (16 + tw, 20 + th), (0, 0, 0), -1)
        cv2.putText(out, hud, (12, 16 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        return out, active, dists


def render(video, analysis_path, out_path, cfg: ActivePlayConfig, csv_path=None, trail_len=40, quiet=False, timeline=False):
    meta, frames = load_analysis(analysis_path)
    cap, fps, W, H = open_video(video)
    tmp = out_path + ".tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    rend = Renderer(meta, cfg, trail_len)
    rows = []
    bar = Progress(len(frames), "render ", quiet=quiet)
    for n, rec in enumerate(frames, 1):
        ok, frame = cap.read()
        if not ok:
            break
        out, active, dists = rend.process(frame, rec)
        if timeline:
            draw_timeline(out, n / len(frames))
        vw.write(out)
        if n % 5 == 0 or n == len(frames):
            bar.update(n)
        roles = {p[0]: (p[5], p[6]) for p in rec["players"]}
        for pid, d in dists.items():
            rows.append([rec["f"], round(rec["f"] / fps, 3), pid, roles[pid][0], roles[pid][1], round(d, 2), int(pid in active)])
    bar.close()
    vw.release()
    cap.release()
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path], check=True)
        import os
        os.remove(tmp)
    else:
        import os
        os.replace(tmp, out_path)
    if csv_path:
        with open(csv_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "time_s", "player_id", "role", "team", "dist_to_ball_yd", "active"])
            w.writerows(rows)
    if not quiet:
        sys.stderr.write(f"rendered -> {out_path}\n")


def preview(video, analysis_path, cfg: ActivePlayConfig, scale=1.0):
    """Interactive viewer: slider = radius (0.5 yd steps), space = pause, r = restart, q = quit."""
    meta, frames = load_analysis(analysis_path)
    cap, fps, W, H = open_video(video)
    rend = Renderer(meta, cfg)
    win = "Active Play"
    cv2.namedWindow(win)
    cv2.createTrackbar("radius x0.5yd", win, int(cfg.radius_yd * 2), 60, lambda v: None)
    paused, i = False, 0
    while i < len(frames):
        cfg.radius_yd = max(cv2.getTrackbarPos("radius x0.5yd", win), 1) / 2.0
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            out, _, _ = rend.process(frame, frames[i])
            if scale != 1.0:
                out = cv2.resize(out, None, fx=scale, fy=scale)
            cv2.imshow(win, out)
            i += 1
        key = cv2.waitKey(max(int(1000 / fps), 1)) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            paused = not paused
        if key == ord("r"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            i = 0
            rend.reset()
    cap.release()
    cv2.destroyAllWindows()
