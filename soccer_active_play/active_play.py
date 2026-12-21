"""Active Play: players within `radius_yd` yards of the ball (ground-plane distance)."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class ActivePlayConfig:
    radius_yd: float = 5.0        # adjustable radius, in yards
    exit_margin: float = 0.15     # hysteresis: once active, stay active until radius * (1 + margin)
    min_active_frames: int = 4    # ...and for at least this many frames (stops 1-frame flicker)
    max_ball_gap: int = 8         # accept the coasting (predicted) ball for this many frames (= tracker max_missed)
    include_referee: bool = False


class ActivePlayEngine:
    def __init__(self, cfg: ActivePlayConfig):
        self.cfg = cfg
        self.hold: dict[int, int] = {}  # player id -> last frame it must stay active until

    def step(self, frame_i, players, ball, ground):
        """players: [(id, box, role)], ball: (x, y, missed) | None. Returns (active {id: dist_yd}, dists {id: dist_yd})."""
        cfg = self.cfg
        dists = {}
        if ball is not None and ball[2] <= cfg.max_ball_gap and ground is not None and ground.ready:
            bx, by = ground.to_ground(ball[0], ball[1])
            for pid, box, role in players:
                if role == "referee" and not cfg.include_referee:
                    continue
                px, py = ground.to_ground((box[0] + box[2]) / 2, box[3])
                dists[pid] = math.hypot(px - bx, py - by)
        active = {}
        exit_r = cfg.radius_yd * (1 + cfg.exit_margin)
        for pid, d in dists.items():
            if d <= cfg.radius_yd:
                if pid not in self.hold or self.hold[pid] < frame_i:
                    self.hold[pid] = frame_i + cfg.min_active_frames
                active[pid] = d
            elif pid in self.hold and (d <= exit_r or frame_i < self.hold[pid]):
                active[pid] = d
        self.hold = {pid: u for pid, u in self.hold.items() if pid in active}
        return active, dists
