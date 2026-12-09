"""
Speed and distance helpers. Positions here are in METRES (pixels / PIXELS_PER_METER),
which is a rough scale; calibrate PIXELS_PER_METER in config.py for real units.
"""
import numpy as np

import config as cfg


def feet_m(box):
    """A person's feet position (bottom centre of the box), in metres."""
    return np.array([(box[0] + box[2]) / 2, box[3]]) / cfg.PIXELS_PER_METER


def center_m(box):
    """Centre of a box, in metres."""
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]) / cfg.PIXELS_PER_METER


def speed_kmh(points, fps):
    """Speed over the recent positions (metres), in km/h."""
    if len(points) < 2:
        return 0.0
    d = np.linalg.norm(points[-1] - points[0])
    return d / ((len(points) - 1) / fps) * 3.6


def players_near_ball(people, ball, radius_px):
    """Return {index_in_people: distance_px} for every person whose feet are within
    radius_px of the ball center. Empty if there is no ball or no people.
    (Switched off in pipeline.py; kept so it can be turned back on.)"""
    if len(people) == 0 or len(ball) == 0:
        return {}
    ball_xy = np.array([(ball.xyxy[0, 0] + ball.xyxy[0, 2]) / 2,
                        (ball.xyxy[0, 1] + ball.xyxy[0, 3]) / 2])
    feet = np.column_stack([(people.xyxy[:, 0] + people.xyxy[:, 2]) / 2, people.xyxy[:, 3]])
    dist = np.linalg.norm(feet - ball_xy, axis=1)
    return {int(i): float(dist[i]) for i in np.flatnonzero(dist <= radius_px)}
