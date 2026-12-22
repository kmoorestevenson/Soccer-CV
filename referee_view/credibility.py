"""Credibility of a call = angle of view + proximity.

  angle score      100 when the incident is within 15 deg of the centre of view, falling to 0 at the edge of the cone
  proximity score  100 within 11 yd (10 m), falling to 0 at 44 yd (40 m)
  credibility      sqrt(angle x proximity), so a poor angle is not made up for by being close, or the other way round

Whether somebody blocked the line of sight is reported next to the score and is not part of it.

These curves are a starting point, not fitted to real decisions. The score rates how good the referee's view was, not
whether the call was right.
"""
from __future__ import annotations

import math

import numpy as np

FULL_ANGLE_DEG = 15.0
FULL_DIST_YD, ZERO_DIST_YD = 11.0, 44.0


def angle_score(off_deg, fov_deg=120.0):
    return float(100 * np.clip((fov_deg / 2 - off_deg) / (fov_deg / 2 - FULL_ANGLE_DEG), 0, 1))


def proximity_score(dist_yd):
    return float(100 * np.clip((ZERO_DIST_YD - dist_yd) / (ZERO_DIST_YD - FULL_DIST_YD), 0, 1))


def credibility(off_deg, dist_yd, fov_deg=120.0):
    return math.sqrt(angle_score(off_deg, fov_deg) * proximity_score(dist_yd))
