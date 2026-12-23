"""Geometry and scoring checks for referee_view (no model or video needed):  python -m pytest tests"""
import math

import cv2
import numpy as np
import pytest

from referee_view import orientation as ori
from referee_view.calibration import TiltedGround, focal_pair, ground_scale
from referee_view.credibility import credibility, proximity_score
from referee_view.events import BOTH, STOPPAGE, WHISTLE, merge, play_stops, typical_speed
from referee_view.field import (ATTACKING, DEFENSIVE, MIDDLE, ball_run, pitch_x, team_on_ball, third_lines,
                                third_of)
from referee_view.marking import Marker, load_marks, save_marks
from referee_view.pipeline import (covered, find_officials, judge_call, judge_calls, moved, same_kit, view_state)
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
    f1, f2, sd, got = focal_pair(p, q)
    assert f1 == pytest.approx(1300, rel=0.02) and f2 == pytest.approx(1350, rel=0.02) and sd < 0.02
    assert np.allclose(got, R, atol=0.003)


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


def test_credibility_parts():
    assert credibility(100, 100) == pytest.approx(100)
    assert credibility(0, 100) == 0 and credibility(100, 0) == 0
    assert credibility(100, 50) > credibility(50, 100)                      # angle counts most
    assert credibility(100, 100, clear=0) == pytest.approx(30)              # a blocked view lowers it
    assert credibility(100, 100, 0) < credibility(100, 100, 0.5) < credibility(100, 100, 1)


def test_proximity_is_strictest_in_the_attacking_third():
    a, m, d = (proximity_score(30, third) for third in (ATTACKING, MIDDLE, DEFENSIVE))
    assert a < m < d
    assert proximity_score(18, ATTACKING) == 100 > proximity_score(19, ATTACKING)


def test_thirds_follow_the_attack():
    assert [third_of(x, 1, 110) for x in (-30, 0, 30)] == [DEFENSIVE, MIDDLE, ATTACKING]
    assert third_of(30, -1, 110) == DEFENSIVE
    assert third_of(5, None, 110) == MIDDLE and third_of(30, None, 110) is None


def test_pitch_position_with_a_turned_camera():
    meta = {"halfway": {"angle": 0.0, "offset": 0.0, "centre": 36.0}}
    # camera turned 45 deg right: a point straight ahead lies right of the halfway line
    assert pitch_x(meta, {"pan": math.radians(45)}, (0.0, 30.0)) == pytest.approx(21.2, abs=0.1)
    for line, x in zip(third_lines(meta, {"pan": 0.3}, 120), (-20, 20)):
        assert pitch_x(meta, {"pan": 0.3}, line[10]) == pytest.approx(x)


def test_team_on_the_ball():
    ball = (0.0, 30.0)
    assert team_on_ball([((1, 30), "player", 1), ((3, 30), "player", 0)], ball) == 1
    assert team_on_ball([((9, 30), "player", 1)], ball) is None
    assert team_on_ball([((1, 30), "player", 1), ((-1.5, 30), "player", 0)], ball) is None  # a duel


def test_ball_run_shows_the_attack():
    assert ball_run(list(np.linspace(-20, 25, 60))) == 1
    assert ball_run(list(np.linspace(13, -11, 60))) == -1
    assert ball_run([5.0] * 60) is None


def match(ball):
    """1 s of a still camera, referee with their back to it in mid-picture."""
    meta = {"fps": 30.0, "W": 1920, "H": 1080, "hfov": 42.0, "player_height_m": 1.78}
    rec = {"cam": [1, 0, 0, 0, 1, 0], "gp": [0.3, 100.0], "players": [[1, 930, 490, 990, 600, "referee", -1], [2, 1000, 330, 1040, 440, "player", 0]], "ball": ball,
           "officials": {"REF": {"box": [930, 490, 990, 600], "facing": [0.0, 1.0]}}}
    return meta, [dict(rec, f=i) for i in range(30)]


def test_call_on_ball_and_on_spot():
    meta, frames = match(ball=[960, 450, 0])
    on_ball = judge_call(meta, frames, 0.5, CFG)
    assert on_ball["credibility"] > 80 and on_ball["line_of_sight"] == SEEN
    assert "third" in on_ball["reason"]  # no halfway line in this clip: said, not guessed
    near_goal = judge_call(meta, frames, 0.5, CFG, third=ATTACKING)
    assert near_goal["credibility"] <= on_ball["credibility"]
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


def test_ground_of_a_camera_looking_down():
    # exact pinhole: 4.2 m up, 15 degrees down, focal length 1100 px
    f, t, high, person = 1100.0, math.radians(15), 4.2 * 1.0936, 1.78 * 1.0936

    def pixel(X, Y, Z):
        v, z = Y * math.cos(t) - Z * math.sin(t), Y * math.sin(t) + Z * math.cos(t)
        return 960 + f * X / z, 540 + f * v / z

    meta = {"W": 1920, "H": 1080, "hfov": 70.0, "player_height_m": 1.78}
    gm = TiltedGround(meta, {"gp": [person / high, 540 - f * math.tan(t)], "fl": f})
    for X, Z in ((0, 20), (8, 12), (-20, 45), (15, 70)):
        got = gm.to_ground(*pixel(X, high, Z))
        assert got == pytest.approx((X, Z), rel=0.01, abs=0.05)
        assert gm.from_ground(*got) == pytest.approx(pixel(X, high, Z), abs=0.5)


def test_play_stops_when_players_go_from_running_to_walking():
    speed = np.r_[np.full(60, 3.5), np.full(20, 1.5), np.full(40, 3.5), np.full(60, 1.4), np.full(30, 3.0)]
    assert play_stops(speed, 30.0) == [pytest.approx(4.0)]           # the 0.7 s lull does not count
    assert play_stops(np.full(90, 1.4), 30.0) == []                  # never was in play


def test_speed_is_measured_on_the_pitch_not_in_the_picture():
    meta, frames = match(ball=None)
    frames = frames * 2
    crowd = lambda dx: [[j, 600 + 80 * j + dx, 300, 630 + 80 * j + dx, 440, "player", 0] for j in range(6)]
    still = [dict(f, players=crowd(0)) for f in frames]
    running = [dict(f, players=crowd(4 * i)) for i, f in enumerate(frames)]
    assert np.nanmax(typical_speed(meta, still)) == pytest.approx(0) and np.nanmin(typical_speed(meta, running)) > 1


def test_a_stoppage_right_after_a_whistle_is_the_same_event():
    got = merge([10.0, 30.0], [11.5, 20.0])
    assert [(e["event"], e["event_s"]) for e in got] == [(BOTH, 10.0), (STOPPAGE, 20.0), (WHISTLE, 30.0)]
    assert got[0]["look_s"] == 9.0


def test_marking_with_keys_and_clicks(tmp_path):
    path = str(tmp_path / "m.csv")
    events = merge([5.0], [12.0, 20.0])
    mk = Marker(events, [], 900, 30.0, on_ground=lambda f, x, y: y > 100, save=lambda m: save_marks(path, m))
    assert mk.frame == 120                                           # 1 s before the whistle
    mk.key("j"); mk.key("d")
    assert mk.frame == 106
    mk.click(50, 40)
    assert mk.mark is None and mk.note                               # in the sky
    mk.click(500, 600)
    mk.click(510, 610)                                               # a second click moves the mark
    mk.key("\r"); mk.key("x")
    assert mk.i == 2 and not mk.done
    mk.key("q")
    saved = load_marks(path)
    assert [(m["event"], m["spot"], m["no_call"]) for m in saved] == [(WHISTLE, (510, 610), False), (STOPPAGE, None, True)]
    assert saved[0]["time_s"] == pytest.approx(106 / 30, abs=0.001)
    assert Marker(events, saved, 900, 30.0).i == 2                   # carries on where it was left


def test_marks_replace_the_ball_and_stoppages_need_one():
    meta, frames = match(ball=[960, 450, 0])
    events = [{"event": WHISTLE, "event_s": 0.8, "look_s": 0}, {"event": STOPPAGE, "event_s": 0.3, "look_s": 0}]
    call, = judge_calls(meta, frames, CFG, lag=0.3, events=events)
    assert call["event"] == WHISTLE and "assumed" in call["incident"] and call["credibility"] > 80
    mark = {"event": WHISTLE, "event_s": 0.8, "time_s": 0.5, "spot": (960, 1000), "no_call": False}
    call, = judge_calls(meta, frames, CFG, events=events, marks=[mark])
    assert call["incident"] == "marked" and call["credibility"] == 0
    assert judge_calls(meta, frames, CFG, events=events, marks=[dict(mark, spot=None, time_s=None, no_call=True)]) == []


def test_a_marked_place_follows_the_camera():
    meta, frames = match(ball=None)
    frames = [dict(f, cam=[1, 0, 5.0 * i, 0, 1, 0]) for i, f in enumerate(frames)]
    assert moved(frames, 0, 10, (500, 600)) == pytest.approx([450, 600])
