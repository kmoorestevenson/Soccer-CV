"""Moments a call may belong to: whistles in the audio, and play coming to a stop.

Play stops when the typical player slows from a run to a walk and stays there. That also catches a call whose whistle was
not heard, but it cannot tell a foul from a throw-in, so a stoppage only becomes a call once somebody marks it.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .pipeline import WHISTLE_LAG_S, foot, ground_of, whistle_times

WHISTLE, STOPPAGE, BOTH = "whistle", "stoppage", "whistle + stoppage"
RUN_YD_S, WALK_YD_S = 2.7, 2.0      # typical player: play is on above the first, stopped below the second
WALK_FOR_S = 1.0                    # ... for at least this long
SLOW_DOWN_S = 1.5                   # players take about this long to slow down after the incident
SAME_EVENT_S = (-1.5, 3.0)          # a stoppage this long before / after a whistle belongs to it
MIN_PLAYERS, MAX_AWAY_YD = 5, 75.0


def typical_speed(meta, frames):
    """Median speed of the players on the pitch in every frame, yards per second (nan when too few are followed)."""
    fps, tracks = meta["fps"], defaultdict(dict)
    for i, rec in enumerate(frames):
        gm = ground_of(meta, rec)
        if gm is None:
            continue
        c, s = math.cos(rec.get("pan", 0.0)), math.sin(rec.get("pan", 0.0))
        for p in rec["players"]:
            x, z = gm.to_ground(*foot(p[1:5]))
            if p[5] == "player" and p[4] > gm.y0 and math.hypot(x, z) < MAX_AWAY_YD:
                tracks[p[0]][i] = (x * c + z * s, z * c - x * s)  # as if the camera had not turned
    h = max(int(round(0.5 * fps)), 1)
    speeds = [[] for _ in frames]
    for t in tracks.values():
        for i in t:
            if i - h in t and i + h in t:
                speeds[i].append(math.dist(t[i - h], t[i + h]) * fps / (2 * h))
    q = max(int(round(0.25 * fps)), 1)
    out = np.full(len(frames), np.nan)
    for i in range(len(frames)):
        if len(speeds[i]) >= MIN_PLAYERS:
            out[i] = np.median(np.concatenate([speeds[j] for j in range(max(i - q, 0), min(i + q + 1, len(frames)))]))
    return out


def play_stops(speed, fps):
    """Times (s) at which play stops: from running to walking, and walking for WALK_FOR_S."""
    n, on, out = int(round(WALK_FOR_S * fps)), False, []
    for i, v in enumerate(speed):
        if v >= RUN_YD_S:
            on = True
        elif on and i + n <= len(speed) and np.all(speed[i:i + n] < WALK_YD_S):
            out.append(i / fps)
            on = False
    return out


def merge(whistles, stops):
    """[{'event', 'event_s', 'look_s'}] in order of time. look_s: about when the incident was."""
    out, left = [], list(stops)
    for w in whistles:
        near = [s for s in left if SAME_EVENT_S[0] <= s - w <= SAME_EVENT_S[1]]
        left = [s for s in left if s not in near]
        out.append({"event": BOTH if near else WHISTLE, "event_s": round(w, 2), "look_s": max(w - WHISTLE_LAG_S, 0.0)})
    out += [{"event": STOPPAGE, "event_s": round(s, 2), "look_s": max(s - SLOW_DOWN_S, 0.0)} for s in left]
    return sorted(out, key=lambda e: e["event_s"])


def find_events(video, meta, frames):
    end = len(frames) / meta["fps"]
    return merge([w for w in whistle_times(video) if w < end], play_stops(typical_speed(meta, frames), meta["fps"]))
