"""Command line:  python -m referee_view {analyze,mark,render,calls,run} ..."""
from __future__ import annotations

import argparse
import os

from soccer_active_play.cli import _add_detector_args, _detector

from . import marking, pipeline
from .events import STOPPAGE, find_events
from .field import ATTACKING, DEFENSIVE, MIDDLE
from .visibility import ViewConfig

THIRDS = {"attacking": ATTACKING, "middle": MIDDLE, "defensive": DEFENSIVE}


def _add_analyze_args(p):
    _add_detector_args(p)
    p.add_argument("--pose-weights", default="yolo26m-pose.pt",
                   help="COCO body-pose model; the default is downloaded by ultralytics on first use")
    p.add_argument("--players-from", help="reuse an Active Play analysis file of the same video (skips the slow detection; "
                                          "its --hfov and --player-height-m are kept)")


def _add_view_args(p):
    p.add_argument("--pitch-length", type=float, default=110.0, help="goal line to goal line, yards (default 110)")
    p.add_argument("--fov", type=float, default=120.0, help="full angle of the view cone, degrees (default 120)")
    p.add_argument("--range", type=float, default=40.0, help="length of the view cone, yards (default 40)")


def _add_call_args(p):
    p.add_argument("--attack", choices=["left", "right"],
                   help="way the team on the ball attacks, as seen in the video (default: worked out from the teams)")
    p.add_argument("--third", choices=list(THIRDS), help="third of the pitch, seen from the team on the ball "
                                                         "(default: worked out from the halfway line)")
    p.add_argument("--at", type=float, nargs="+", help="incident time(s) in seconds (default: the marked incidents, and "
                                                           "every whistle not looked at yet)")
    p.add_argument("--whistle-lag", type=float, default=pipeline.WHISTLE_LAG_S,
                   help="seconds between an incident and its whistle, when it is not marked (default 1.0)")
    p.add_argument("--marks", help="marks file (default: <video>.marks.csv, when there is one)")


def _analyze(a, out):
    from .orientation import PoseEstimator
    return pipeline.analyze(a.video, out, None if a.players_from else _detector(a), PoseEstimator(a.pose_weights, a.device),
                            a.players_from, a.hfov, a.player_height_m, a.max_frames)


def _print(calls):
    if not calls:
        print("no calls: no whistle was heard and nothing is marked. Use mark, or give the incident time with --at")
    for c in calls:
        head = f"{c['time_s']:7.2f} s  "
        if c["credibility"] is None:
            print(head + f"not scored: {c['reason']}")
        else:
            print(head + f"credibility {c['credibility']:3d}  (incident {c['incident']}; angle {c['angle_score']}, {c['angle_off_deg']} deg off centre; "
                         f"proximity {c['proximity_score']}, {c['distance_yd']} yd, {c['third'] or 'third not known'}; "
                         f"line of sight {c['line_of_sight']}, x{c['sight_factor']})")
            if c["reason"]:
                print(" " * 11 + c["reason"])


def _mark(a, path):
    meta, frames = pipeline.load_view(a.analysis)
    marks, fps = marking.load_marks(path), meta["fps"]
    events = find_events(a.video, meta, frames)
    known = [{"event": m["event"], "event_s": m["event_s"], "look_s": m["event_s"]} for m in marks]
    for e in known + [{"event": "added", "event_s": t, "look_s": t} for t in a.at if t < len(frames) / fps]:
        if all(abs(e["event_s"] - o["event_s"]) > marking.SAME_S for o in events):
            events.append(e)
    if not events:
        raise SystemExit("no whistle or stoppage found: give a time to stop at with --at")
    events.sort(key=lambda e: e["event_s"])

    def on_ground(i, x, y):
        gm = pipeline.ground_of(meta, frames[i])
        return gm is None or y > gm.y0 + 2 / gm.k

    marking.run_window(a.video, marking.Marker(events, marks, len(frames), fps, on_ground,
                                               lambda m: marking.save_marks(path, m)))
    print(f"{sum(bool(m['spot']) for m in marks)} marked, {sum(m['no_call'] for m in marks)} without a call, "
          f"{sum(marking.mark_of(marks, e['event_s']) is None for e in events)} left -> {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="referee_view")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("analyze", help="find the players and the referee's facing once; writes an analysis file")
    p.add_argument("video"); p.add_argument("-o", "--out")
    _add_analyze_args(p)

    p = sub.add_parser("mark", help="click where each incident happened; stops at every whistle and stoppage")
    p.add_argument("video"); p.add_argument("analysis")
    p.add_argument("--marks", help="marks file (default: <video>.marks.csv)")
    p.add_argument("--at", type=float, nargs="+", default=[], help="more times (s) to stop at, for calls that were not found")

    p = sub.add_parser("render", help="video with the view cone, the blocked areas and the top-down map")
    p.add_argument("video"); p.add_argument("analysis"); p.add_argument("-o", "--out")
    p.add_argument("--csv", help="write what the referee could see of every player, per frame")
    _add_view_args(p); _add_call_args(p)

    p = sub.add_parser("calls", help="credibility of calls, with a still image of each")
    p.add_argument("video"); p.add_argument("analysis"); p.add_argument("-o", "--out", help="folder for calls.csv and stills")
    p.add_argument("--spot", type=float, nargs=2, metavar=("X", "Y"),
                   help="pixel position of the incident on the ground (default: the ball); needs one --at time")
    _add_view_args(p); _add_call_args(p)

    p = sub.add_parser("run", help="analyze + render")
    p.add_argument("video"); p.add_argument("-o", "--out"); p.add_argument("--csv")
    _add_analyze_args(p); _add_view_args(p); _add_call_args(p)

    a = ap.parse_args(argv)
    stem = os.path.splitext(a.video)[0]
    if a.cmd == "analyze":
        _analyze(a, a.out or stem + ".refview.json.gz")
        return
    marks_path = a.marks or stem + ".marks.csv"
    if a.cmd == "mark":
        _mark(a, marks_path)
        return
    cfg = ViewConfig(fov_deg=a.fov, range_yd=a.range, pitch_length_yd=a.pitch_length)
    third = THIRDS.get(a.third)
    if a.cmd == "run":
        meta, frames = _analyze(a, stem + ".refview.json.gz")
    else:
        meta, frames = pipeline.load_view(a.analysis)
    if a.marks and not os.path.exists(a.marks):
        ap.error(f"no marks file {a.marks}")
    marks = marking.load_marks(marks_path)
    events = [] if a.at and a.cmd == "calls" else find_events(a.video, meta, frames)
    left = sum(e["event"] == STOPPAGE and marking.mark_of(marks, e["event_s"]) is None for e in events)
    if left and not a.at:
        print(f"{left} stoppage(s) not marked, so not scored:  python -m referee_view mark")
    if a.cmd == "calls":
        if a.spot and (not a.at or len(a.at) != 1):
            ap.error("--spot needs exactly one --at time")
        calls = pipeline.judge_calls(meta, frames, cfg, a.at, a.spot, a.whistle_lag, a.attack, third, events, marks)
        folder = a.out or stem + ".calls"
        for path in pipeline.call_images(a.video, meta, frames, calls, cfg, folder):
            print("still ->", path)
        os.makedirs(folder, exist_ok=True)
        pipeline.write_calls(os.path.join(folder, "calls.csv"), calls)
        _print(calls)
        return
    calls = pipeline.judge_calls(meta, frames, cfg, a.at, None, a.whistle_lag, a.attack, third, events, marks)
    pipeline.render(a.video, meta, frames, a.out or stem + ".refview.mp4", cfg, calls, a.csv, events=events)
    _print(calls)


if __name__ == "__main__":
    main()
