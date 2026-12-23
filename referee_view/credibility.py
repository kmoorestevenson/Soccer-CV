"""Credibility of a call, 0 to 100.

    credibility = angle^0.6 x proximity^0.4 x line of sight

  angle          the biggest part. 100 when the incident is within 15 deg of the centre of view, 0 at the edge of the cone
  proximity      how close the referee was, against how close they should be. That depends on the third the ball is in,
                 seen from the team on the ball, and on the defensive pressure:

                                    100 within    0 from
                   attacking third    18 yd        40 yd
                   middle third       22 yd        50 yd
                   defensive third    26 yd        60 yd

                 Full pressure makes both distances 30% shorter.
  line of sight  1 with a clear view, down to 0.3 when the incident was completely hidden. In Johansen & Erikstad (2021)
                 27% of decisions were right with a poor insight against 86% with a good one, a ratio of 0.3

Angle and proximity multiply, so a call on something the referee was not facing scores 0 however close they stood.
All numbers are a starting point, not fitted to real decisions. The score rates how good the referee's view was, not
whether the call was right.
"""
from __future__ import annotations

import numpy as np

from .field import ATTACKING, DEFENSIVE, MIDDLE

ANGLE_WEIGHT = 0.6
FULL_ANGLE_DEG = 15.0
DISTANCES_YD = {ATTACKING: (18.0, 40.0), MIDDLE: (22.0, 50.0), DEFENSIVE: (26.0, 60.0)}  # full score within, zero from
PRESSURE_SHRINK = 0.3
HIDDEN_FACTOR = 0.3


def angle_score(off_deg, fov_deg=120.0):
    return float(100 * np.clip((fov_deg / 2 - off_deg) / (fov_deg / 2 - FULL_ANGLE_DEG), 0, 1))


def proximity_score(dist_yd, third=MIDDLE, pressure=0.0):
    full, zero = (d * (1 - PRESSURE_SHRINK * pressure) for d in DISTANCES_YD[third])
    return float(100 * np.clip((zero - dist_yd) / (zero - full), 0, 1))


def sight_factor(clear):
    return HIDDEN_FACTOR + (1 - HIDDEN_FACTOR) * float(clear)


def credibility(angle, proximity, clear=1.0):
    """angle, proximity: scores 0..100; clear: share 0..1 of the incident with an open line of sight."""
    return angle ** ANGLE_WEIGHT * proximity ** (1 - ANGLE_WEIGHT) * sight_factor(clear)
