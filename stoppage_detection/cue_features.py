"""
Turn the per-frame cues around one whistle into a handful of numbers (one row for a classifier).

Everything is measured relative to the moment the whistle starts (t0), in windows before and after
it. Positions are divided by the frame width, so clips of different sizes give comparable numbers.
A feature that cannot be computed (e.g. the ball was never seen) is NaN; train_baseline.py fills
those in and also learns from the fact that they were missing.

Deliberately NOT used: where in the clip the whistle sits, the clip's length or resolution. Those
describe how the clip was cut, not what happened, and could leak the label.
"""
import math

import numpy as np

NAN = float("nan")

FEATURE_NAMES = [
    # a player on the ground / players in contact
    "fallen_frac", "fallen_longest_s", "contact_frac", "contact_max",
    # the ball
    "ball_seen_pre", "ball_seen_post", "ball_exit", "ball_speed_pre", "ball_speed_post", "ball_moved_post",
    # the players' movement: does play freeze after the whistle?
    "speed_pre", "speed_post", "speed_drop", "speed_ratio", "n_players_pre", "n_players_post",
    # the referee
    "ref_seen_pre", "ref_ball_dist_pre",
    # the whistle itself
    "w_dur", "w_freq", "w_loud", "burst_size",
]


def _win(frames, a, b):
    return [f for f in frames if a <= f["t"] <= b]


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else NAN


def _frac(items, cond):
    return sum(1 for f in items if cond(f)) / len(items) if items else NAN


def _longest_run_s(items, cond, dt):
    best = run = 0
    for f in items:
        run = run + 1 if cond(f) else 0
        best = max(best, run)
    return best * dt


def _ball_speed(items, width, fps):
    """Median ball speed in frame-widths per second, from consecutive frames with a detected ball."""
    speeds = []
    for a, b in zip(items, items[1:]):
        if a["ball"] is not None and b["ball"] is not None and b["t"] > a["t"]:
            d = math.hypot(b["ball"][0] - a["ball"][0], b["ball"][1] - a["ball"][1])
            speeds.append(d / width / (b["t"] - a["t"]))
    return float(np.median(speeds)) if len(speeds) >= 2 else NAN


def compute_features(frames, whistle, frame_size, fps, burst_size=1):
    """frames: one dict per video frame -
         t (seconds from the clip start), ball ((x, y) in pixels or None), ball_exit (edge name or None),
         fallen (players on the ground), contacts (opposing players overlapping), n_players, ref_in_frame,
         ref_feet (list of (x, y)), mean_speed_kmh (or None)
       whistle: dict with start, duration, freq_hz, loud_db (as from whistle_timestamps.detect_whistles)
       Returns {feature name: float}."""
    W = float(frame_size[0])
    dt = 1.0 / fps
    t0 = whistle["start"]

    fall_win = _win(frames, t0 - 0.5, t0 + 1.5)
    fall_long = _win(frames, t0 - 1.0, t0 + 2.0)
    contact_win = _win(frames, t0 - 1.0, t0 + 0.5)
    pre1, post = _win(frames, t0 - 1.0, t0), _win(frames, t0 + 0.3, t0 + 1.5)
    pre_ball, post_ball = _win(frames, t0 - 1.5, t0), _win(frames, t0 + 0.3, t0 + 1.5)
    after = [f for f in _win(frames, t0 + 0.3, t0 + 2.0) if f["ball"] is not None]

    ref_ball = []
    for f in pre1:
        if f["ball"] is not None and f.get("ref_feet"):
            ref_ball.append(min(math.hypot(x - f["ball"][0], y - f["ball"][1]) for x, y in f["ref_feet"]) / W)

    speed_pre = _mean([f.get("mean_speed_kmh") for f in _win(frames, t0 - 1.5, t0)])
    speed_post = _mean([f.get("mean_speed_kmh") for f in post])
    out = {
        "fallen_frac": _frac(fall_win, lambda f: f["fallen"] > 0),
        "fallen_longest_s": _longest_run_s(fall_long, lambda f: f["fallen"] > 0, dt) if fall_long else NAN,
        "contact_frac": _frac(contact_win, lambda f: f["contacts"] > 0),
        "contact_max": float(max((f["contacts"] for f in contact_win), default=NAN)),
        "ball_seen_pre": _frac(pre1, lambda f: f["ball"] is not None),
        "ball_seen_post": _frac(_win(frames, t0, t0 + 1.5), lambda f: f["ball"] is not None),
        "ball_exit": float(any(f.get("ball_exit") for f in _win(frames, t0 - 4.0, t0 + 0.5))) if frames else NAN,
        "ball_speed_pre": _ball_speed(pre_ball, W, fps),
        "ball_speed_post": _ball_speed(post_ball, W, fps),
        "ball_moved_post": (math.hypot(after[-1]["ball"][0] - after[0]["ball"][0],
                                       after[-1]["ball"][1] - after[0]["ball"][1]) / W) if len(after) >= 2 else NAN,
        "speed_pre": speed_pre,
        "speed_post": speed_post,
        "speed_drop": speed_pre - speed_post,
        "speed_ratio": speed_post / speed_pre if speed_pre == speed_pre and speed_pre > 0.5 and speed_post == speed_post else NAN,
        "n_players_pre": _mean([f.get("n_players") for f in pre1]),
        "n_players_post": _mean([f.get("n_players") for f in post]),
        "ref_seen_pre": _frac(pre1, lambda f: f.get("ref_in_frame")),
        "ref_ball_dist_pre": float(np.mean(ref_ball)) if ref_ball else NAN,
        "w_dur": float(whistle.get("duration", NAN)),
        "w_freq": float(whistle.get("freq_hz", NAN)),
        "w_loud": float(whistle.get("loud_db", NAN)),
        "burst_size": float(burst_size),
    }
    return {name: out[name] for name in FEATURE_NAMES}
