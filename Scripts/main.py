"""
Soccer video analysis: detect players, goalkeepers, the referee and the ball, highlight them on the
video, and (optionally) mark and categorize the stoppages the referee whistles.

Usage: python main.py match.mp4 match_annotated.mp4
       python main.py match.mp4 out.mp4 --weights weights.pt
       python main.py match.mp4 out.mp4 --detect-whistles --keep-audio   # mark and categorize stoppages
       python main.py match.mp4 --stoppages-only                         # just list whistles + stoppages, no video
       python main.py match.mp4 out.mp4 --ball-report report/            # how well the ball is found
Requires: pip install ultralytics supervision opencv-python numpy scipy   (ffmpeg on the PATH for whistles/audio)
          All the .py files in this folder must stay together. Settings you may want to change are in config.py.
"""
import argparse

import cv2
import supervision as sv
from ultralytics import YOLO

import audio_mux
import ball_finder
import ball_track
import pipeline
import roles
import stoppage_tracker


def parse_args():
    ap = argparse.ArgumentParser(description="Soccer detection + metrics, with referee whistle stoppages.")
    ap.add_argument("source", nargs="?", default="match.mp4")
    ap.add_argument("target", nargs="?", default="match_annotated.mp4")
    ap.add_argument("--weights", default="yolo11m.pt",
                    help="YOLO weights file (e.g. your own trained weights.pt)")
    ap.add_argument("--detect-whistles", action="store_true",
                    help="find the referee's whistles in the audio; each one marks a stoppage, which is "
                         "categorized (foul, ball out of play, period end, ...) and shown on the video")
    ap.add_argument("--whistle-csv", default="stoppages.csv",
                    help="with --detect-whistles: where to save the stoppages (times, category, evidence)")
    ap.add_argument("--stoppages-only", action="store_true",
                    help="only report the whistles and categorized stoppages (printed and saved to --whistle-csv); "
                         "no annotated video is written. Implies --detect-whistles")
    ap.add_argument("--keep-audio", action="store_true",
                    help="copy the original audio into the output video (it is silent otherwise)")
    ap.add_argument("--ball-report", metavar="DIR", default=None,
                    help="save a ball detection report into DIR: coverage, gaps, per-window table (CSV + summary), "
                         "and raw frames worth labeling (long misses, possible cleat mix-ups)")
    return ap.parse_args()


def count_frames(path):
    """Number of frames in the video (0 if unknown)."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return max(total, 0)


def progress(frames, total, fps):
    """Yield (index, frame) while showing progress: a live bar with percent, speed and time left
    (tqdm, which supervision installs), or a line every 5% / 500 frames if tqdm is not available."""
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None
    if tqdm is not None:
        yield from enumerate(tqdm(frames, total=total or None, unit="frame", dynamic_ncols=True,
                                  bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} frames [{elapsed}<{remaining}, {rate_fmt}]"))
        return
    step = max(total // 20, 1) if total else 500
    for idx, frame in enumerate(frames):
        yield idx, frame
        if (idx + 1) % step == 0:
            pct = f" ({(idx + 1) / total:.0%})" if total else ""
            print(f"  {idx + 1}{'/' + str(total) if total else ''} frames{pct}, {(idx + 1) / fps:.0f} s of video")


def print_ball_results(analyzer, report_dir, fps):
    track = analyzer.ball_track
    if track is None:
        return
    track.finish(analyzer.frames_seen - 1)
    if report_dir:
        print("\n" + ball_track.write_report(track, report_dir, fps))
        saver = analyzer.suspect_saver
        saver.finish()
        print(f"Ball report saved to {report_dir}/ "
              f"({saver.count['miss']} missed-ball frames and {saver.count['foot']} "
              f"possible-cleat frames saved for labeling; see saved_frames.csv)")
    else:
        n_real = sum(1 for e in track.log if e[1] == "real")
        print(f"\nBall detected in {n_real / max(len(track.log), 1):.0%} of frames "
              f"(run with --ball-report DIR for gaps, per-window numbers and frames to label)")


def main():
    args = parse_args()
    if args.stoppages_only:
        args.detect_whistles = True
    model = YOLO(args.weights)
    fps = sv.VideoInfo.from_video_path(args.source).fps or 25.0

    role_classifier = roles.RoleClassifier(model, args.source)           # asks for jersey colors, learns teams
    stoppages = stoppage_tracker.StoppageTracker(args.source, fps, args.whistle_csv) if args.detect_whistles else None
    saver = ball_track.SuspectSaver(args.ball_report, fps) if args.ball_report else None
    analyzer = pipeline.MatchAnalyzer(model, fps, role_classifier, ball_finder.BallFinder(model),
                                      stoppages=stoppages, suspect_saver=saver)

    if args.stoppages_only:
        # the video is still analysed frame by frame (the categories need the ball and the players),
        # but nothing is drawn to disk
        print("Analyzing video (no output video)...")
        total = count_frames(args.source)
        for idx, frame in progress(sv.get_video_frames_generator(args.source), total, fps):
            analyzer.process_frame(frame, idx)
    else:
        print("Annotating video...")
        sv.process_video(source_path=args.source, target_path=args.target, show_progress=True, callback=analyzer.process_frame)

    print_ball_results(analyzer, args.ball_report, fps)
    if stoppages is not None:
        stoppages.finish()
    if args.keep_audio and not args.stoppages_only:
        audio_mux.add_audio_back(args.target, args.source)


if __name__ == "__main__":
    main()
