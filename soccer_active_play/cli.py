"""Command line:  python -m soccer_active_play {analyze,render,run,preview} ..."""
from __future__ import annotations

import argparse
import os

from .active_play import ActivePlayConfig
from .detectors import ColorBlobDetector, make_detector, parse_class_map
from . import pipeline


def _add_detector_args(p):
    p.add_argument("--detector", choices=["yolo", "color"], default="yolo")
    p.add_argument("--weights", help="YOLO weights: .pt (needs ultralytics) or .onnx (required for --detector yolo)")
    p.add_argument("--class-map", help="override, e.g. '0:ball,1:goalkeeper,2:player,3:referee' "
                                       "(default: read from the model's own class names)")
    p.add_argument("--imgsz", type=int, help="inference size (default 1280; the model was trained at 640 - try both)")
    p.add_argument("--ball-fallback-imgsz", type=int, default=640,
                   help="when the main pass finds no ball, retry the full frame at this size (default 640; 0 = off). "
                        "Catches the large ball in zoomed-in shots")
    p.add_argument("--ball-tiles", action="store_true",
                   help="when both passes miss the ball, also retry on native-resolution tiles (slow)")
    p.add_argument("--ball-weights", help="separate ball-only model (.pt): the ball comes from it, players, goalkeepers "
                                          "and referees from --weights")
    p.add_argument("--ball-imgsz", type=int, default=1280, help="ball-only model input size (default 1280)")
    p.add_argument("--ball-model-conf", type=float, default=0.25, help="ball-only model confidence (default 0.25)")
    p.add_argument("--no-ball-squash", action="store_true",
                   help="letterbox the frame for the ball-only model instead of stretching it to a square "
                        "(the Roboflow ball model was trained on stretched images, so squashing is the default)")
    p.add_argument("--keep-people-ball", action="store_true",
                   help="with --ball-weights: use the --weights model's ball when the ball-only model finds none")
    p.add_argument("--player-conf", type=float, default=0.35)
    p.add_argument("--ball-conf", type=float, default=0.10)
    p.add_argument("--device", help="e.g. 0, cuda:0, mps, cpu (ultralytics .pt only)")
    p.add_argument("--hfov", type=float, default=70.0, help="assumed horizontal field of view, degrees")
    p.add_argument("--player-height-m", type=float, default=1.78)
    p.add_argument("--max-frames", type=int)


def _add_ap_args(p):
    p.add_argument("--radius", type=float, default=5.0, help="active-play radius in yards (default 5)")
    p.add_argument("--exit-margin", type=float, default=0.15)
    p.add_argument("--min-active-frames", type=int, default=4)
    p.add_argument("--include-referee", action="store_true")
    p.add_argument("--csv", help="write per-frame distances / active flags")
    p.add_argument("--timeline", action="store_true", help="draw a playback progress bar along the bottom of the video")


def _cfg(a):
    return ActivePlayConfig(a.radius, a.exit_margin, include_referee=a.include_referee, min_active_frames=a.min_active_frames)


def _detector(a):
    if a.detector == "color":
        return ColorBlobDetector()
    if not a.weights:
        raise SystemExit("--weights model.pt|model.onnx is required for --detector yolo (or use --detector color)")
    conf = {"player": a.player_conf, "goalkeeper": a.player_conf, "referee": a.player_conf, "ball": a.ball_conf}
    return make_detector(a.weights, parse_class_map(a.class_map) if a.class_map else None, a.imgsz, conf,
                         a.ball_tiles, a.device, a.ball_fallback_imgsz, a.ball_weights, a.ball_imgsz,
                         a.ball_model_conf, not a.no_ball_squash, a.keep_people_ball)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="soccer_active_play")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("analyze", help="detect + track a video once; writes an analysis file")
    p.add_argument("video"); p.add_argument("-o", "--out", default=None)
    _add_detector_args(p)

    p = sub.add_parser("render", help="render highlighted video from an analysis file (any radius)")
    p.add_argument("video"); p.add_argument("analysis"); p.add_argument("-o", "--out", default=None)
    _add_ap_args(p)

    p = sub.add_parser("run", help="analyze + render")
    p.add_argument("video"); p.add_argument("-o", "--out", default=None)
    _add_detector_args(p); _add_ap_args(p)

    p = sub.add_parser("preview", help="interactive viewer with a radius slider")
    p.add_argument("video"); p.add_argument("analysis")
    _add_ap_args(p)

    p = sub.add_parser("export", help="export .pt to ONNX (needs ultralytics) for CPU/onnxruntime use")
    p.add_argument("weights"); p.add_argument("--imgsz", type=int, default=1280)

    a = ap.parse_args(argv)
    if a.cmd == "export":
        try:
            from ultralytics import YOLO
        except ImportError:
            raise SystemExit("export needs ultralytics: pip install -U ultralytics")
        print("exported ->", YOLO(a.weights).export(format="onnx", imgsz=a.imgsz, simplify=True))
        return
    stem = os.path.splitext(a.video)[0]
    if a.cmd == "analyze":
        pipeline.analyze(a.video, _detector(a), a.out or stem + ".analysis.json.gz", a.hfov, a.player_height_m, a.max_frames)
    elif a.cmd == "render":
        pipeline.render(a.video, a.analysis, a.out or stem + ".active.mp4", _cfg(a), a.csv, timeline=a.timeline)
    elif a.cmd == "run":
        ana = stem + ".analysis.json.gz"
        pipeline.analyze(a.video, _detector(a), ana, a.hfov, a.player_height_m, a.max_frames)
        pipeline.render(a.video, ana, a.out or stem + ".active.mp4", _cfg(a), a.csv, timeline=a.timeline)
    elif a.cmd == "preview":
        pipeline.preview(a.video, a.analysis, _cfg(a))


if __name__ == "__main__":
    main()
