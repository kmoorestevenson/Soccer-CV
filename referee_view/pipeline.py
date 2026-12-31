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
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from soccer_active_play import pipeline as active_play
from soccer_active_play.camera import apply
from soccer_active_play.pipeline import Progress, load_analysis, open_video

from . import orientation as ori
from . import field
from .calibration import TiltedGround, calibrate, sample_step
from .credibility import angle_score, credibility, proximity_score, sight_factor
from .drawing import draw_frame, frame_size
from .marking import mark_of
from .visibility import NOT_IN_VIEW, ViewConfig, status, view_label

BALL_MAX_GAP = 8        # accept a coasting ball for this many frames, as Active Play does
BALL_MAX_FAR_YD = 12.0  # a "ball" further than this from everybody is not used
WHISTLE_LAG_S = 1.0     # a whistle comes about this long after what it is for
OFFICIALS = ("REF", "AR1", "AR2")
MIN_ASSISTANT_S = 0.8   # an assistant has to be found for at least this long
MAX_RUN_YD_S = 8.0
CARD_S = 3.0            # how long the call card stays on screen
TAG_S = 1.5             # ... and the tag of a whistle
POSSESSION_S = 3.0      # possession and the way of the attack are read over this long before the incident
CALL_WINDOW_S = 0.5     # a call is judged on the frames this close to the incident


# ------------------------------------------------------------------ geometry helpers
def ground_of(meta, rec):
    return TiltedGround(meta, rec) if rec["gp"] else None


def foot(box):
    return (box[0] + box[2]) / 2, box[3]


def cam_matrix(rec):
    C = np.eye(3)
    C[:2] = np.array(rec["cam"]).reshape(2, 3)
    return C


def moved(frames, a, b, px):
    """The place at pixel px of frame a, as a pixel of frame b, following the camera."""
    return apply(np.linalg.inv(cam_matrix(frames[b])), apply(cam_matrix(frames[a]), [px]))[0].tolist()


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


def middle_distance(meta, frames, path):
    """Mean distance in yards from a path to the middle of the players (small for the main referee)."""
    out = []
    for i, box in path.items():
        gm = ground_of(meta, frames[i])
        others = [] if gm is None else [gm.to_ground(*foot(p[1:5])) for p in frames[i]["players"] if p[5] != "referee"]
        if others:
            out.append(math.dist(gm.to_ground(*foot(box)), np.median(others, axis=0)))
    return float(np.mean(out)) if out else np.inf


def reachable(meta, frames, person, path):
    """Could the person seen on `person` also be the one on `path`: never at once, and close enough to run there."""
    if person.keys() & path.keys():
        return False
    a, b = min(((i, j) for i in (min(person), max(person)) for j in (min(path), max(path))), key=lambda t: abs(t[0] - t[1]))
    gm = ground_of(meta, frames[b])
    if gm is None:
        return False
    x, y = foot(_move(frames[a], frames[b], person[a]))
    if y <= gm.y0 + 2 / gm.k:
        return False
    d = math.dist(gm.to_ground(x, y), gm.to_ground(*foot(path[b])))
    return d < 4.0 + MAX_RUN_YD_S * abs(a - b) / meta["fps"]


def same_kit(a, b):
    """Do two shirt colours (a, b of Lab, centred on grey) belong to the officials of one match? Hue, as light varies."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.hypot(*a) < 15:  # black or grey kit
        return math.dist(a, b) < 20
    diff = math.degrees(abs(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)))
    return np.hypot(*b) > 10 and diff < 35


def shirt_colours(video, paths, samples=9):
    """Median shirt colour (a, b of Lab, centred on grey) of every path."""
    cap, *_ = open_video(video)
    out = []
    for path in paths:
        ks, cols = sorted(path), []
        for i in np.unique(np.linspace(0, len(ks) - 1, samples).astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, ks[i])
            ok, img = cap.read()
            x1, y1, x2, y2 = path[ks[i]]
            w, h = x2 - x1, y2 - y1
            crop = img[max(int(y1 + .2 * h), 0):int(y1 + .42 * h), max(int(x1 + .3 * w), 0):int(x2 - .3 * w)] if ok else None
            if crop is not None and crop.size:
                cols.append(np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)[1:])
        out.append(np.median(cols, axis=0) - 128.0 if cols else np.zeros(2))
    cap.release()
    return out


def fill_gaps(frames, path, max_gap):
    """Box per frame; gaps up to max_gap frames are filled from the camera and the person's own movement."""
    out, known = [None] * len(frames), sorted(path)
    for a, b in zip(known, known[1:] + [None]):
        out[a] = [round(float(v), 1) for v in path[a]]
        if b is None or b - a - 1 > max_gap:
            continue
        for i in range(a + 1, b):
            w = (i - a) / (b - a)
            here = (1 - w) * _move(frames[a], frames[i], path[a]) + w * _move(frames[b], frames[i], path[b])
            out[i] = [round(float(v), 1) for v in here]
    return out


def find_officials(meta, frames, colours_of=None, max_gap=15):
    """{'REF': boxes, 'AR1': boxes, ...}: one box or None per frame for the main referee and up to two assistants.

    The main referee is the person nearest the middle of the players. Others only count as assistants in the same kit,
    which leaves out bibs and spectators that the detector takes for referees. Paths broken by a gap are joined when the
    same person could have run from one to the other. colours_of(paths) gives the shirt colours; None skips the check.
    """
    paths = [p for p in referee_paths(frames, max_gap) if len(p) >= 5]
    if not paths:
        return {}
    longest = max(len(p) for p in paths)
    dist = [middle_distance(meta, frames, p) for p in paths]
    main = min((i for i, p in enumerate(paths) if len(p) >= 0.25 * longest), key=lambda i: dist[i])
    kit = colours_of(paths) if colours_of else None
    left = [i for i in range(len(paths)) if i != main and (kit is None or same_kit(kit[main], kit[i]))]
    people = []
    for name in OFFICIALS:
        if name == "REF":
            first = main
        else:
            left.sort(key=lambda i: -len(paths[i]))
            if not left or len(paths[left[0]]) < MIN_ASSISTANT_S * meta["fps"]:
                break
            first = left.pop(0)
        person, joined = dict(paths[first]), True
        while joined:
            joined = False
            for i in sorted(left, key=lambda i: min(abs(a - b) for a in (min(person), max(person))
                                                    for b in (min(paths[i]), max(paths[i])))):
                if abs(dist[i] - dist[first]) < 12 and reachable(meta, frames, person, paths[i]):
                    person.update(paths[i])
                    left.remove(i)
                    joined = True
                    break
        people.append((name, person))
    return {name: fill_gaps(frames, person, max_gap) for name, person in people}


def sideways_speed(frames, refs, i, fps, half=5):
    """Referee's sideways speed in body heights per second with the camera motion removed."""
    a, b = max(i - half, 0), min(i + half, len(frames) - 1)
    if refs[i] is None or refs[a] is None or refs[b] is None or a == b:
        return 0.0
    inv = np.linalg.inv(cam_matrix(frames[i]))
    pa, pb = (apply(inv, apply(cam_matrix(frames[j]), [foot(refs[j])]))[0] for j in (a, b))
    return float((pb[0] - pa[0]) / max(refs[i][3] - refs[i][1], 1.0) / ((b - a) / fps))


def covered(box, players, share=0.25):
    """Is somebody standing in front of this person? The pose model then reads the wrong body."""
    x1, y1, x2, y2 = box
    for p in players:
        a1, b1, a2, b2 = p[1:5]
        inter = max(min(x2, a2) - max(x1, a1), 0) * max(min(y2, b2) - max(y1, b1), 0)
        if b2 > y2 and inter > share * (x2 - x1) * (y2 - y1) and not same_person(p[1:5], box):
            return True
    return False


def add_facing(meta, frames, name, refs, keypoints):
    """Write rec['officials'][name] = {'box', 'facing' (X, Z) or None} from the raw keypoints of every frame."""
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
        if r is not None:
            rec["officials"][name] = {"box": r, "facing": None if v is None else [round(float(c), 4) for c in v]}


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
    meta["halfway"] = field.find_halfway(video, frames, lambda rec: ground_of(meta, rec), sample_step(meta["fps"]))
    if not meta["halfway"]:
        sys.stderr.write("halfway line not found: calls need --third\n")
    people = find_officials(meta, frames, lambda paths: shirt_colours(video, paths))
    cap, *_ = open_video(video)
    bar, kps = Progress(len(frames), "ref pose", quiet=quiet), {name: [] for name in people}
    for i, rec in enumerate(frames):
        rec["officials"] = {}
        ok, frame = cap.read()
        for name, boxes in people.items():
            r = boxes[i]
            # half a body at the edge of the picture gives a wrong shoulder width
            whole = r is not None and r[0] > 6 and r[2] < meta["W"] - 6 and not covered(r, rec["players"])
            kps[name].append(pose.keypoints(frame, r) if ok and whole else None)
        if (i + 1) % 5 == 0 or i + 1 == len(frames):
            bar.update(i + 1)
    bar.close()
    cap.release()
    for name, boxes in people.items():
        add_facing(meta, frames, name, boxes, kps[name])
    with gzip.open(out_path, "wt") as fh:
        json.dump({"meta": meta, "frames": frames}, fh)
    if not quiet:
        n = len(frames) or 1
        for name in OFFICIALS:
            found = [r["officials"][name] for r in frames if name in r["officials"]]
            faced = sum(bool(o["facing"]) for o in found)
            sys.stderr.write(f"{name}: in {100 * len(found) / n:.0f}% of frames, facing known in {100 * faced / n:.0f}%\n")
        sys.stderr.write(f"analysis -> {out_path}\n")
    return meta, frames


def load_view(path):
    meta, frames = load_analysis(path)
    if frames and "officials" not in frames[0]:
        raise SystemExit(f"{path} has no referee data. Make it with:  python -m referee_view analyze")
    return meta, frames


# ------------------------------------------------------------------ one frame
def same_person(a, b):
    """Boxes of one person: feet within a third of the height of each other, and of similar height."""
    h = max(a[3] - a[1], b[3] - b[1])
    return math.dist(foot(a), foot(b)) < 0.33 * h and min(a[3] - a[1], b[3] - b[1]) > 0.6 * h


def view_state(meta, rec, cfg: ViewConfig, spot_px=None):
    """What every official can see in one frame, or None when no official has a known facing direction.

    {'gm', 'thirds', 'marked', 'officials': {name: {'ref', 'facing', 'box', 'people', 'players', 'spot'}}}
    spot_px: pixel position of the incident; defaults to the ball.
    """
    gm = ground_of(meta, rec)
    if gm is None:
        return None
    spot, from_ball = None, spot_px is None
    if from_ball and rec["ball"] is not None and rec["ball"][2] <= BALL_MAX_GAP:
        spot_px = rec["ball"][:2]
    everybody = [(p, gm.to_ground(*foot(p[1:5]))) for p in rec["players"]]
    if spot_px is not None and spot_px[1] > gm.y0 + 2 / gm.k:
        spot = gm.to_ground(*spot_px)
        if from_ball and min((math.dist(spot, q) for _, q in everybody), default=np.inf) > BALL_MAX_FAR_YD:
            spot = None  # a ball in the air or among the spectators: its place on the ground is not known
    views = {name: official_view(gm, o, everybody, spot, spot_px, cfg)
             for name, o in rec["officials"].items() if o["facing"]}
    if not views:
        return None
    return {"gm": gm, "officials": views, "marked": not from_ball, "thirds": field.third_lines(meta, rec, cfg.pitch_length_yd)}


def official_view(gm, official, everybody, spot, spot_px, cfg):
    pos, facing = gm.to_ground(*foot(official["box"])), official["facing"]
    others = [(p, q) for p, q in everybody if not same_person(p[1:5], official["box"])]
    view = {"ref": pos, "facing": facing, "box": official["box"], "people": [q for _, q in others], "players": [], "spot": None}
    for i, (p, q) in enumerate(others):
        if p[5] == "referee":
            continue
        label, clear, off, dist = status(pos, facing, q, [o for j, (_, o) in enumerate(others) if j != i], cfg)
        view["players"].append({"id": p[0], "box": p[1:5], "pos": q, "role": p[5], "team": p[6], "label": label,
                                "clear": clear, "off": off, "dist": dist})
    if spot is not None:
        # the people in the incident are what the official has to see, not what blocks it
        block = [o for _, o in others if math.dist(o, spot) > 1.0]
        label, clear, off, dist = status(pos, facing, spot, block, cfg)
        view["spot"] = {"px": list(spot_px), "pos": spot, "label": label, "clear": clear, "off": off, "dist": dist}
    return view


# ------------------------------------------------------------------ calls
def whistle_times(video):
    """Whistle start times (s) from the stoppage tool's audio detector."""
    folder = str(Path(__file__).resolve().parent.parent / "stoppage_detection")
    if folder not in sys.path:
        sys.path.append(folder)
    from whistle_timestamps import detect_whistles, extract_audio
    try:
        audio = extract_audio(video, 16000)
    except SystemExit as e:  # no audio track (some Hudl streams): carry on without whistles
        print(f"no whistles: {str(e).splitlines()[0]}")
        return []
    return [e["start"] for e in detect_whistles(audio, 16000)]


def find_events(video, meta, frames, lag=WHISTLE_LAG_S):
    """The stoppages: for now, every whistle in the audio. look_s: about when the incident was."""
    return [{"event": "whistle", "event_s": round(w, 2), "look_s": max(w - lag, 0.0)}
            for w in whistle_times(video) if w < len(frames) / meta["fps"]]


def read_attack(meta, frames, first, last, spots_px):
    """Way the team on the ball attacks (+1 right, -1 left, None when not known), from the frames first..last.

    Possession decides when one team clearly has the ball; in a duel or a scramble, the way the ball has travelled does.
    """
    votes, xs = Counter(), []
    for rec, px in zip(frames[first:last + 1], spots_px[first:last + 1]):
        gm = ground_of(meta, rec)
        if gm is None or px is None or px[1] <= gm.y0 + 2 / gm.k:
            continue
        at = gm.to_ground(*px)
        votes[field.team_on_ball(teams_on_ground(gm, rec), at)] += 1
        if meta.get("halfway"):
            xs.append(field.pitch_x(meta, rec, at))
    votes.pop(None, None)
    team, n = votes.most_common(1)[0] if votes else (None, 0)
    if n < 3 or n < 0.75 * sum(votes.values()):
        team = None
    right = field.right_hand_team(meta, frames, lambda rec: ground_of(meta, rec))
    if team is None or right is None:
        return field.ball_run(xs)
    return -1 if team == right else 1


def teams_on_ground(gm, rec):
    return [(gm.to_ground(*foot(p[1:5])), p[5], p[6]) for p in rec["players"]]


def judge_call(meta, frames, t, cfg: ViewConfig, spot_px=None, attack=None, third=None):
    """Main referee's view of the incident at time t (s): medians over the frames within CALL_WINDOW_S.

    spot_px is a pixel in the frame at time t; it is moved with the camera in the frames around it. attack ('left' /
    'right', the way the team on the ball attacks) and third override what is read from the video.
    """
    fps = meta["fps"]
    mid = int(round(t * fps))
    call = {"time_s": round(t, 2), "frame": mid, "credibility": None,
            "incident": "ball (assumed)" if spot_px is None else "marked"}
    if not 0 <= mid < len(frames):
        return dict(call, reason="outside the analyzed part of the video")
    half = int(round(CALL_WINDOW_S * fps))
    before, end = max(mid - int(round(POSSESSION_S * fps)), 0), min(mid + half, len(frames) - 1)
    spots_px = [None] * len(frames)
    for i in range(before, end + 1):
        if spot_px is not None:
            spots_px[i] = moved(frames, mid, i, spot_px)
        elif frames[i]["ball"] is not None and frames[i]["ball"][2] <= BALL_MAX_GAP:
            spots_px[i] = frames[i]["ball"][:2]

    way = {"right": 1, "left": -1}.get(attack) or read_attack(meta, frames, before, mid, spots_px)
    spots, xs, no_ref = [], [], 0
    for i in range(max(mid - half, 0), end + 1):
        rec = frames[i]
        st = view_state(meta, rec, cfg, spots_px[i] if spot_px is not None else None)
        ref = st and st["officials"].get("REF")
        no_ref += not ref
        if ref and ref["spot"]:
            spots.append((i, ref["spot"]))
            xs.append(field.pitch_x(meta, rec, ref["spot"]["pos"]))
    if len(spots) < 3:
        return dict(call, reason="referee not found or facing unknown" if no_ref > half
                    else "ball not found: mark the incident (mark) or give --spot" if spot_px is None
                    else "the marked place is not on the ground")

    unknown = []
    if third is None and meta.get("halfway"):
        third = field.third_of(float(np.median(xs)), way, cfg.pitch_length_yd)
    if third is None:
        unknown.append("third not known, scored as the middle third: give --third, or --attack left/right")
    med = {k: float(np.median([s[k] for _, s in spots])) for k in ("clear", "off", "dist")}
    angle, near = angle_score(med["off"], cfg.fov_deg), proximity_score(med["dist"], third or field.MIDDLE)
    call.update(frame=min(spots, key=lambda s: abs(s[0] - mid))[0],
                credibility=round(credibility(angle, near, med["clear"])),
                angle_score=round(angle), proximity_score=round(near), sight_factor=round(sight_factor(med["clear"]), 2),
                angle_off_deg=round(med["off"]), distance_yd=round(med["dist"], 1),
                third=third or "", attack={1: "right", -1: "left"}.get(way, ""),
                clear_pct=round(100 * med["clear"]), line_of_sight=view_label(med["off"], med["clear"], cfg),
                frames_used=len(spots), reason="; ".join(unknown))
    if spot_px is not None:
        call["spot_px"] = spots_px[call["frame"]]
    if call["line_of_sight"] == NOT_IN_VIEW:
        call["reason"] = "; ".join(["incident outside the referee's field of view"] + unknown)
    return call


def judge_calls(meta, frames, cfg, at=None, spot_px=None, attack=None, third=None, events=(), marks=()):
    """Calls at the given incident times, or else every marked incident plus every whistle nobody has looked at.

    For such a whistle the incident is taken to be at the ball, a little before it (look_s).
    """
    if at:
        return [judge_call(meta, frames, t, cfg, spot_px, attack, third) for t in at]
    calls = [dict(judge_call(meta, frames, m["time_s"], cfg, m["spot"], attack, third), event=m["event"], event_s=m["event_s"])
             for m in marks if m["spot"]]
    calls += [dict(judge_call(meta, frames, e["look_s"], cfg, None, attack, third), event=e["event"],
                   event_s=e["event_s"])
              for e in events if mark_of(marks, e["event_s"]) is None]
    return sorted(calls, key=lambda c: c["event_s"])


CALL_FIELDS = ["event", "event_s", "time_s", "incident", "credibility", "angle_score", "proximity_score", "sight_factor", "angle_off_deg",
               "distance_yd", "third", "attack", "line_of_sight", "clear_pct", "frames_used", "reason"]


def write_calls(path, calls):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, CALL_FIELDS, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(calls)


def call_images(video, meta, frames, calls, cfg, folder):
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
        img = draw_frame(img, view_state(meta, frames[c["frame"]], cfg, c.get("spot_px")), cfg, c)
        paths.append(os.path.join(folder, f"call_{c['time_s']:.2f}s.jpg"))
        cv2.imwrite(paths[-1], img)
    cap.release()
    return paths


# ------------------------------------------------------------------ render
def render(video, meta, frames, out_path, cfg: ViewConfig, calls=(), csv_path=None, quiet=False, events=()):
    cap, fps, W, H = open_video(video)
    tmp = out_path + ".tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size(W, H))
    rows, bar = [], Progress(len(frames), "render ", quiet=quiet)
    for n, rec in enumerate(frames, 1):
        ok, img = cap.read()
        if not ok:
            break
        t = rec["f"] / fps
        near = min((c for c in calls if c.get("spot_px") and abs(t - c["time_s"]) <= 2 * CALL_WINDOW_S),
                   key=lambda c: abs(t - c["time_s"]), default=None)  # around a marked incident, that place replaces the ball
        st = view_state(meta, rec, cfg, near and moved(frames, near["frame"], n - 1, near["spot_px"]))
        tag = next((e["event"] for e in events if 0 <= t - e["event_s"] < TAG_S), None)
        shown = [c for c in calls if c["credibility"] is not None and 0 <= t - c.get("event_s", c["time_s"]) < CARD_S]
        vw.write(draw_frame(img, st, cfg, shown[-1] if shown else None, tag))
        if st:
            rows += [[rec["f"], round(t, 3), name, p["id"], p["role"], p["team"], p["label"], round(100 * p["clear"]),
                      round(p["off"], 1), round(p["dist"], 1)] for name, v in st["officials"].items() for p in v["players"]]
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
            w.writerow(["frame", "time_s", "official", "player_id", "role", "team", "view", "clear_pct", "angle_off_deg",
                        "dist_yd"])
            w.writerows(rows)
    if not quiet:
        sys.stderr.write(f"rendered -> {out_path}\n")
