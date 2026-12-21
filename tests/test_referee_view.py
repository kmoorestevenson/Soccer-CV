"""Geometry and scoring checks for referee_view (no model or video needed):  python -m pytest tests"""
import math

import cv2
import numpy as np
import pytest

from referee_view import orientation as ori
from referee_view.calibration import focal_pair, ground_scale
from referee_view.credibility import credibility
from referee_view.pipeline import covered, find_officials, judge_call, same_kit, view_state
from referee_view.visibility import (BLOCKED, HIDDEN, NOT_IN_VIEW, OUTSIDE, SEEN, VISIBLE, ViewConfig, classify,
                                     clear_fraction, status)

CFG = ViewConfig()
REF, AWAY = (0.0, 20.0), (0.0, 1.0)


def kps(yaw_deg, h=100.0, width=0.19):
    """Keypoints of a standing person seen straight ahead. yaw 0 = back to camera, 90 = facing image right."""
    a = math.radians(yaw_deg)
    k = np.zeros((17, 3))
    k[:, 2] = 1.0
    k[ori.L_SH, 0], k[ori.R_SH, 0] = -width * h / 2 * math.cos(a), width * h / 2 * math.cos(a)
    k[ori.NOSE, 0] = 0.05 * h * math.sin(a)
    return k


@pytest.mark.parametrize("yaw", range(-180, 180, 30))
def test_facing_recovers_yaw(yaw):
    k = kps(yaw)
    v = ori.facing_vector(ori.shoulder_ratio(k, 100.0), ori.side_evidence(k, 100.0), 0.19, ray=0.0)
    got = math.degrees(math.atan2(v[0], v[1]))
    assert abs((got - yaw + 180) % 360 - 180) < 20


def test_facing_is_rotated_by_line_of_sight():
    # back to the camera while standing 30 deg to the right: faces along the line of sight, not straight up the map
    v = ori.facing_vector(-0.19, 0.0, 0.19, ray=math.radians(30))
    assert np.allclose(v, [0.5, math.cos(math.radians(30))])


def test_focal_length_from_a_panning_camera():
    rng = np.random.default_rng(0)
    p = rng.uniform([-900, -500], [900, 200], (400, 2))
    R = cv2.Rodrigues(np.array([0.01, 0.12, 0.0]))[0]
    r = np.c_[p / 1300.0, np.ones(400)] @ R.T
    q = r[:, :2] / r[:, 2:] * 1350.0 + rng.normal(0, 0.4, (400, 2))
    f1, f2, sd = focal_pair(p, q)
    assert f1 == pytest.approx(1300, rel=0.02) and f2 == pytest.approx(1350, rel=0.02) and sd < 0.02


def test_ground_scale_with_a_tilting_camera():
    rng = np.random.default_rng(0)
    frames = []
    for i in range(40):
        y = rng.uniform(400, 950, 12)
        h = 0.4 * (y - (200 + 3 * i)) * rng.normal(1, 0.04, 12)
        frames.append({"players": [[j, 100, b - a, 150, b, "player", 0] for j, (a, b) in enumerate(zip(h, y))]})
    k, y0 = ground_scale(frames, 1920, 1080)
    assert k == pytest.approx(0.4, rel=0.06) and abs(y0[20] - 260) < 15


def test_smoothing_fills_short_gaps_only():
    up = np.array([0.0, 1.0])
    out = ori.smooth_directions([up] * 10 + [None] * 8 + [up] * 10 + [None] * 40)
    assert all(v is not None for v in out[:28]) and out[-1] is None


def test_player_casts_a_shadow():
    X, Z = np.array([0.0, 0.0, 5.0, 0.0, 0.0]), np.array([25.0, 35.0, 35.0, 10.0, 65.0])
    got = classify(REF, AWAY, [(0.0, 30.0)], X, Z, CFG)
    # in front of the player, behind them, to the side, behind the referee, too far
    assert got.tolist() == [VISIBLE, BLOCKED, VISIBLE, OUTSIDE, OUTSIDE]


def test_status_of_players():
    assert status(REF, AWAY, (0.0, 35.0), [(0.0, 30.0)], CFG)[0] == HIDDEN
    assert status(REF, AWAY, (0.0, 30.0), [(0.0, 35.0)], CFG)[0] == SEEN
    assert status(REF, AWAY, (0.0, 10.0), [], CFG)[0] == NOT_IN_VIEW
    assert 0 < clear_fraction(REF, (0.0, 35.0), [(0.3, 34.0)], CFG) < 1


def test_credibility_needs_both_angle_and_proximity():
    assert credibility(0, 8) == 100
    assert credibility(60, 8) == 0 and credibility(0, 44) == 0
    assert credibility(10, 12) > credibility(40, 12) > credibility(40, 30)


def match(ball):
    """1 s of a still camera, referee with their back to it in mid-picture."""
    meta = {"fps": 30.0, "W": 1920, "H": 1080, "hfov": 42.0, "player_height_m": 1.78}
    rec = {"cam": [1, 0, 0, 0, 1, 0], "gp": [0.3, 100.0], "players": [[1, 930, 490, 990, 600, "referee", -1], [2, 1000, 330, 1040, 440, "player", 0]], "ball": ball,
           "officials": {"REF": {"box": [930, 490, 990, 600], "facing": [0.0, 1.0]}}}
    return meta, [dict(rec, f=i) for i in range(30)]


def test_call_on_ball_and_on_spot():
    meta, frames = match(ball=[960, 450, 0])
    on_ball = judge_call(meta, frames, 0.5, CFG)
    assert on_ball["credibility"] > 90 and on_ball["line_of_sight"] == SEEN
    behind = judge_call(meta, frames, 0.5, CFG, spot_px=(960, 1000))
    assert behind["credibility"] == 0 and behind["line_of_sight"] == NOT_IN_VIEW


def test_call_without_ball_or_facing_is_not_scored():
    meta, frames = match(ball=None)
    assert judge_call(meta, frames, 0.5, CFG)["credibility"] is None
    for f in frames:
        f["officials"] = {}
    assert view_state(meta, frames[0], CFG) is None
    assert "referee" in judge_call(meta, frames, 0.5, CFG, spot_px=(960, 450))["reason"]


def officials_clip(main_from=0, bib=False):
    meta, _ = match(ball=None)
    crowd = [[j, 700 + 60 * j, 400, 730 + 60 * j, 520, "player", 0] for j in range(8)]
    frames = []
    for i in range(30):
        main, assistant = [900 + 2 * i, 420, 940 + 2 * i, 540], [100, 200, 120, 260]
        frames.append({"f": i, "cam": [1, 0, 5 * i, 0, 1, 0], "gp": [0.3, 100.0], "players": crowd,
                       "refs": [[*assistant, 0.9]] + ([] if 10 <= i < 16 or i < main_from else [[*main, 0.8]])
                       + ([[1700, 200, 1720, 260, 0.5]] if bib else [])})
    return meta, frames


def test_referee_and_assistant_are_told_apart_through_gaps():
    got = find_officials(*officials_clip())
    assert list(got) == ["REF", "AR1"]
    assert all(abs(b[0] - (900 + 2 * i)) < 3 for i, b in enumerate(got["REF"]))
    assert all(b[0] == 100 for b in got["AR1"])


def test_assistant_is_not_called_referee_before_the_referee_appears():
    got = find_officials(*officials_clip(main_from=18))
    assert got["REF"][:18] == [None] * 18 and got["REF"][20] and got["AR1"][0]


def test_bibs_in_another_colour_are_left_out():
    lime, orange = (-50, 45), (30, 45)
    colours = lambda paths: [orange if min(p.values())[0] == 1700 else lime for p in paths]
    assert list(find_officials(*officials_clip(bib=True), colours)) == ["REF", "AR1"]
    assert same_kit(lime, (-25, 13)) and not same_kit(lime, (4, 4)) and same_kit((0, 0), (5, 5))


def test_ball_far_from_everybody_is_ignored():
    meta, frames = match(ball=[100, 260, 0])
    assert view_state(meta, frames[0], CFG)["officials"]["REF"]["spot"] is None


def test_someone_in_front_covers_an_official():
    ar = [100, 200, 130, 270]
    assert covered(ar, [[1, 95, 215, 130, 300, "player", 0]])
    assert not covered(ar, [[1, 95, 180, 130, 260, "player", 0]])       # behind
    assert not covered(ar, [[1, 101, 201, 131, 271, "referee", -1]])    # the official's own box
