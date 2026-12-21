"""analyze (slow, once) -> analysis file with the referee's facing; render / calls (fast) read it back."""
from __future__ import annotations

import csv
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from soccer_active_play import pipeline as active_play
from soccer_active_play.camera import apply
from soccer_active_play.ground import GroundModel
from soccer_active_play.pipeline import Progress, load_analysis, open_video

from . import orientation as ori
from .calibration import calibrate
from .credibility import angle_score, credibility, proximity_score
from .drawing import draw_frame, frame_size
from .visibility import NOT_IN_VIEW, ViewConfig, status, view_label

BALL_MAX_GAP = 8        # accept a coasting ball for this many frames, as Active Play does
BALL_MAX_FAR_YD = 12.0  # a "ball" further than this from everybody is not used
WHISTLE_LAG_S = 1.0     # a whistle comes about this long after what it is for
CARD_S = 3.0            # how long the call card stays on screen
CALL_WINDOW_S = 0.5     # a call is judged on the frames this close to the incident


# ------------------------------------------------------------------ geometry helpers
def ground_of(meta, rec):
    if not rec["gp"]:
        return None
    gm = GroundModel(meta["W"], meta["H"], meta["hfov"], meta["player_height_m"], k=rec["gp"][0], y0=rec["gp"][1])
    if rec.get("fl"):  # measured zoom of this frame instead of the assumed --hfov
        gm.f = rec["fl"]
    return gm


def foot(box):
    return (box[0] + box[2]) / 2, box[3]


def cam_matrix(rec):
    C = np.eye(3)
    C[:2] = np.array(rec["cam"]).reshape(2, 3)
    return C


# ------------------------------------------------------------------ analyze
def _move(rec_from, rec_to, box):
    """A box from one frame placed in another, following the camera."""
    M = np.linalg.inv(cam_matrix(rec_to)) @ cam_matrix(rec_from)
    x1, y1, x2, y2 = box
    (cx, y), = apply(M, [((x1 + x2) / 2, y2)])
    s = math.hypot(M[0, 0], M[1, 0])
    return np.array([cx - s * (x2 - x1) / 2, y - s * (y2 - y1), cx + s * (x2 - x1) / 2, y])


def referee_boxes(rec):
    if "refs" in rec:
        return [b[:4] for b in rec["refs"]]
    return [p[1:5] for p in rec["players"] if p[5] == "referee"]  # analysis files from before "refs" was stored


def referee_paths(frames, max_gap=15):
    """Link the referee boxes of all frames into paths {frame: box}, one per person."""
    paths = []
    for i, rec in enumerate(frames):
        live = [p for p in paths if i - max(p) <= max_gap]
        boxes, pairs = referee_boxes(rec), []
        for a, p in enumerate(live):
            last = max(p)
            prev = _move(frames[last], rec, p[last])
            for b, box in enumerate(boxes):
                h = max(box[3] - box[1], prev[3] - prev[1], 8.0)
                d = math.dist(foot(prev), foot(box)) / h
                if d < 0.8 + 0.08 * (i - last - 1):
                    pairs.append((d, a, b))
        used_p, used_b = set(), set()
        for _, a, b in sorted(pairs):
            if a not in used_p and b not in used_b:
                live[a][i] = boxes[b]
                used_p.add(a); used_b.add(b)
        paths += [{i: box} for b, box in enumerate(boxes) if b not in used_b]
    return paths


def pick_referee(meta, frames, max_gap=15):
    """Box of the main referee in every frame (None when not found).

    Assistants and lime bibs are also detected as referees. The main referee is the path that stays nearest the middle
    of the players. Gaps up to max_gap frames are filled by following the camera and the referee's own movement.
    """
    ranked = []
    for path in referee_paths(frames, max_gap):
        if len(path) < 5:
            continue
        cost = []
        for i, box in path.items():
            gm = ground_of(meta, frames[i])
            others = [] if gm is None else [gm.to_ground(*foot(p[1:5])) for p in frames[i]["players"] if p[5] != "referee"]
            if others:
                cost.append(math.dist(gm.to_ground(*foot(box)), np.median(others, axis=0)))
        if cost:
            ranked.append((np.mean(cost), path))
    out = [None] * len(frames)
    for _, path in sorted(ranked, key=lambda r: r[0]):
        known = sorted(path)
        for a, b in zip(known, known[1:] + [None]):
            for i in range(a, b or a + 1):
                if out[i] is not None:
                    continue
                here = _move(frames[a], frames[i], path[a])
                if i > a:
                    w = (i - a) / (b - a)
                    here = (1 - w) * here + w * _move(frames[b], frames[i], path[b])
                out[i] = [round(float(v), 1) for v in here]
    return out


def sideways_speed(frames, refs, i, fps, half=5):
    """Referee's sideways speed in body heights per second with the camera motion removed."""
    a, b = max(i - half, 0), min(i + half, len(frames) - 1)
    if refs[i] is None or refs[a] is None or refs[b] is None or a == b:
        return 0.0
    inv = np.linalg.inv(cam_matrix(frames[i]))
    pa, pb = (apply(inv, apply(cam_matrix(frames[j]), [foot(refs[j])]))[0] for j in (a, b))
    return float((pb[0] - pa[0]) / max(refs[i][3] - refs[i][1], 1.0) / ((b - a) / fps))


def add_facing(meta, frames, refs, keypoints):
    """Write rec['ref'] = {'box', 'facing' (X, Z) or None} from the raw keypoints of every frame."""
    heights = []
    for rec, r in zip(frames, refs):
        gm = ground_of(meta, rec) if r is not None else None
        # height expected at that spot: the box itself is wrong when somebody stands right behind
        heights.append(None if gm is None else max(gm.k * (r[3] - gm.y0), 2.0))
    ratios = [None if h is None else ori.shoulder_ratio(k, h) for k, h in zip(keypoints, heights)]
    full = ori.full_shoulder_width(ratios)
    vecs = []
    for i, (rec, r, k, ratio) in enumerate(zip(frames, refs, keypoints, ratios)):
        gm = ground_of(meta, rec)
        if ratio is None or gm is None:
            vecs.append(None)
            continue
        X, Z = gm.to_ground(*foot(r))
        side = ori.side_evidence(k, heights[i], sideways_speed(frames, refs, i, meta["fps"]))
        vecs.append(ori.facing_vector(ratio, side, full, math.atan2(X, Z)))
    for rec, r, v in zip(frames, refs, ori.smooth_directions(vecs)):
        rec["ref"] = None if r is None else {
            "box": r, "facing": None if v is None else [round(float(c), 4) for c in v]}


def analyze(video, out_path, detector=None, pose=None, players_from=None, hfov=70.0, player_height_m=1.78,
            max_frames=None, quiet=False):
    """players_from: an existing Active Play analysis of the same video, to skip detecting the players again."""
    if players_from:
        meta, frames = load_analysis(players_from)
        frames = frames[:max_frames] if max_frames else frames
    else:
        meta, frames = active_play.analyze(video, detector, out_path, hfov, player_height_m, max_frames, quiet)
    if not calibrate(video, meta, frames, quiet):
        sys.stderr.write(f"camera barely moves, zoom not measured: assuming --hfov {meta['hfov']:g}\n")
    refs = pick_referee(meta, frames)
    cap, *_ = open_video(video)
    bar, kps = Progress(len(frames), "ref pose", quiet=quiet), []
    for i, r in enumerate(refs, 1):
        ok, frame = cap.read()
        # half a body at the edge of the picture gives a wrong shoulder width
        whole = r is not None and r[0] > 6 and r[2] < meta["W"] - 6
        kps.append(pose.keypoints(frame, r) if ok and whole else None)
        if i % 5 == 0 or i == len(refs):
            bar.update(i)
    bar.close()
    cap.release()
    add_facing(meta, frames, refs, kps)
    with gzip.open(out_path, "wt") as fh:
        json.dump({"meta": meta, "frames": frames}, fh)
    if not quiet:
        n = len(frames) or 1
        found = sum(r["ref"] is not None for r in frames)
        faced = sum(bool(r["ref"] and r["ref"]["facing"]) for r in frames)
        sys.stderr.write(f"referee in {100 * found / n:.0f}% of frames, facing known in {100 * faced / n:.0f}%\n"
                         f"analysis -> {out_path}\n")
    return meta, frames


def load_view(path):
    meta, frames = load_analysis(path)
    if frames and "ref" not in frames[0]:
        raise SystemExit(f"{path} has no referee data. Make it with:  python -m referee_view analyze")
    return meta, frames


# ------------------------------------------------------------------ one frame
def same_person(a, b):
    """Boxes of one person: feet within a third of the height of each other, and of similar height."""
    h = max(a[3] - a[1], b[3] - b[1])
    return math.dist(foot(a), foot(b)) < 0.33 * h and min(a[3] - a[1], b[3] - b[1]) > 0.6 * h


def view_state(meta, rec, cfg: ViewConfig, spot_px=None):
    """Everything known about the referee's view in one frame, or None without a referee and a facing direction.

    spot_px: pixel position of the incident; defaults to the ball.
    """
    gm, ref = ground_of(meta, rec), rec["ref"]
    if gm is None or not ref or not ref["facing"]:
        return None
    pos = gm.to_ground(*foot(ref["box"]))
    others = [(p, gm.to_ground(*foot(p[1:5]))) for p in rec["players"] if not same_person(p[1:5], ref["box"])]
    st = {"gm": gm, "ref": pos, "facing": ref["facing"], "ref_box": ref["box"], "people": [q for _, q in others],
          "players": [], "spot": None}
    for i, (p, q) in enumerate(others):
        if p[5] == "referee":
            continue
        label, clear, off, dist = status(pos, ref["facing"], q, [o for j, (_, o) in enumerate(others) if j != i], cfg)
        st["players"].append({"id": p[0], "box": p[1:5], "pos": q, "role": p[5], "team": p[6], "label": label,
                              "clear": clear, "off": off, "dist": dist})
    from_ball = spot_px is None
    if from_ball and rec["ball"] is not None and rec["ball"][2] <= BALL_MAX_GAP:
        spot_px = rec["ball"][:2]
    if spot_px is not None and spot_px[1] > gm.y0 + 2 / gm.k:
        q = gm.to_ground(*spot_px)
        if from_ball and min((math.dist(q, o) for _, o in others), default=np.inf) > BALL_MAX_FAR_YD:
            return st  # a ball in the air or among the spectators: its place on the ground is not known
        # the people in the incident are what the referee has to see, not what blocks it
        block = [o for _, o in others if math.dist(o, q) > 1.0]
        label, clear, off, dist = status(pos, ref["facing"], q, block, cfg)
        st["spot"] = {"px": list(spot_px), "pos": q, "label": label, "clear": clear, "off": off, "dist": dist,
                      "angle_score": angle_score(off, cfg.fov_deg), "proximity_score": proximity_score(dist),
                      "credibility": credibility(off, dist, cfg.fov_deg)}
    return st


# ------------------------------------------------------------------ calls
def whistle_times(video):
    """Whistle start times (s) from the stoppage tool's audio detector."""
    folder = str(Path(__file__).resolve().parent.parent / "stoppage_detection")
    if folder not in sys.path:
        sys.path.append(folder)
    from whistle_timestamps import detect_whistles, extract_audio
    return [e["start"] for e in detect_whistles(extract_audio(video, 16000), 16000)]


def judge_call(meta, frames, t, cfg: ViewConfig, spot_px=None):
    """Referee's view of the incident at time t (s): medians over the frames within CALL_WINDOW_S.

    spot_px is a pixel in the frame at time t; it is moved with the camera in the frames around it.
    """
    fps = meta["fps"]
    mid = int(round(t * fps))
    call = {"time_s": round(t, 2), "frame": mid, "credibility": None}
    if not 0 <= mid < len(frames):
        return dict(call, reason="outside the analyzed part of the video")
    half = int(round(CALL_WINDOW_S * fps))
    spots, no_ref = [], 0
    for rec in frames[max(mid - half, 0): mid + half + 1]:
        px = None
        if spot_px is not None:
            px = apply(np.linalg.inv(cam_matrix(rec)), apply(cam_matrix(frames[mid]), [spot_px]))[0].tolist()
        st = view_state(meta, rec, cfg, px)
        no_ref += st is None
        if st and st["spot"]:
            spots.append((rec["f"], st["spot"]))
    if len(spots) < 3:
        return dict(call, reason="referee not found or facing unknown" if no_ref > half
                    else "ball not found: give the incident's position with --spot")
    med = {k: float(np.median([s[k] for _, s in spots]))
           for k in ("angle_score", "proximity_score", "clear", "off", "dist")}
    call.update(frame=min(spots, key=lambda s: abs(s[0] - mid))[0],
                credibility=round(math.sqrt(med["angle_score"] * med["proximity_score"])),
                angle_score=round(med["angle_score"]), proximity_score=round(med["proximity_score"]),
                angle_off_deg=round(med["off"]), distance_yd=round(med["dist"], 1),
                clear_pct=round(100 * med["clear"]), line_of_sight=view_label(med["off"], med["clear"], cfg),
                frames_used=len(spots), reason="")
    if call["line_of_sight"] == NOT_IN_VIEW:
        call["reason"] = "incident outside the referee's field of view"
    return call


def judge_calls(video, meta, frames, cfg, at=None, spot_px=None, lag=WHISTLE_LAG_S):
    """Calls at the given incident times, or at every whistle (incident taken as `lag` s before it)."""
    if at:
        return [judge_call(meta, frames, t, cfg, spot_px) for t in at]
    end = len(frames) / meta["fps"]
    return [dict(judge_call(meta, frames, max(w - lag, 0.0), cfg), whistle_s=round(w, 2))
            for w in whistle_times(video) if w < end]


CALL_FIELDS = ["whistle_s", "time_s", "credibility", "angle_score", "proximity_score", "angle_off_deg", "distance_yd",
               "line_of_sight", "clear_pct", "frames_used", "reason"]


def write_calls(path, calls):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, CALL_FIELDS, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(calls)


def call_images(video, meta, frames, calls, cfg, folder, spot_px=None):
    """One annotated still per scored call."""
    os.makedirs(folder, exist_ok=True)
    cap, *_ = open_video(video)
    paths = []
    for c in calls:
        if c["credibility"] is None:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, c["frame"])
        ok, img = cap.read()
        if not ok:
            continue
        img = draw_frame(img, view_state(meta, frames[c["frame"]], cfg, spot_px), cfg, c)
        paths.append(os.path.join(folder, f"call_{c['time_s']:.2f}s.jpg"))
        cv2.imwrite(paths[-1], img)
    cap.release()
    return paths


# ------------------------------------------------------------------ render
def render(video, meta, frames, out_path, cfg: ViewConfig, calls=(), csv_path=None, quiet=False):
    cap, fps, W, H = open_video(video)
    tmp = out_path + ".tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size(W, H))
    rows, bar = [], Progress(len(frames), "render ", quiet=quiet)
    for n, rec in enumerate(frames, 1):
        ok, img = cap.read()
        if not ok:
            break
        st = view_state(meta, rec, cfg)
        t = rec["f"] / fps
        shown = [c for c in calls if c["credibility"] is not None and 0 <= t - c.get("whistle_s", c["time_s"]) < CARD_S]
        vw.write(draw_frame(img, st, cfg, shown[-1] if shown else None))
        if st:
            rows += [[rec["f"], round(t, 3), p["id"], p["role"], p["team"], p["label"], round(100 * p["clear"]),
                      round(p["off"], 1), round(p["dist"], 1)] for p in st["players"]]
        if n % 5 == 0 or n == len(frames):
            bar.update(n)
    bar.close()
    vw.release()
    cap.release()
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-i", video, "-map", "0:v", "-map", "1:a?",
                        "-shortest", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-movflags", "+faststart", out_path], check=True)
        os.remove(tmp)
    else:
        os.replace(tmp, out_path)
    if csv_path:
        with open(csv_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "time_s", "player_id", "role", "team", "view", "clear_pct", "angle_off_deg", "dist_to_ref_yd"])
            w.writerows(rows)
    if not quiet:
        sys.stderr.write(f"rendered -> {out_path}\n")
