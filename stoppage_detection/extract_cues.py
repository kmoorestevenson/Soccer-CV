"""
Turn your labeled clips into a table of numbers for train_baseline.py.

  python extract_cues.py clips/ --weights weights.pt

Reads clips/labels.csv (written by label_clips.py), runs the detector on every labeled clip, finds the
referee's whistle in the clip's audio, measures what happens around it (a player on the ground,
contact, the ball, whether play freezes, ...) and writes clips/cues.csv: one row per clip.

  * The match of a clip is the name of its sub-folder (clips/match_a/foul_1.mp4 -> "match_a"). Keep one
    folder per match: the training script keeps every match entirely on one side of its train/test split.
  * Clips with no detectable whistle are left out (and listed). Use --fallback-anchor SECONDS to
    measure them around a fixed time instead.
  * It can be stopped and restarted: clips already in cues.csv are skipped (--redo to recompute).
  * --fast skips the slow tiled ball search; the cues need the ball only roughly.

Needs: ultralytics, supervision, opencv-python, numpy, scipy, ffmpeg (same as main.py). Only your clips
are read; nothing is uploaded anywhere.
"""
import argparse
import csv
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import supervision as sv
from ultralytics import YOLO

import ball_finder
import config as cfg
import cue_features
import label_clips
import pipeline
import roles
import stoppage
import stoppage_tracker

META = ["clip", "match", "label", "anchored", "n_whistles", "anchor_t", "rule_category", "rule_confidence", "rule_foul"]
RULE_FOUL = {"Foul or injury (player down)", "Foul (contact)"}      # rule categories that count as "foul"


def match_of(clip):
    parts = Path(clip).parts
    return parts[0] if len(parts) > 1 else "unknown"


def read_done(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["clip"]: r for r in csv.DictReader(fh)}


def write_table(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=META + cue_features.FEATURE_NAMES, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


class Progress:
    """One live line: clip x of N, frames of this clip, total percent and time left (judged by frames
    done so far across ALL clips, so the estimate is steadier than per-clip timing). When the output
    is not a terminal (a log file), it prints a plain line at every 25% of a clip instead."""

    def __init__(self, total_frames, n_clips):
        self.total, self.n_clips = max(total_frames, 1), n_clips
        self.done_before, self.t0 = 0, time.time()
        self.live = sys.stdout.isatty()
        self.clip_no, self.name, self.clip_frames, self._last = 0, "", 0, 0.0

    def start_clip(self, clip_no, name, clip_frames):
        self.clip_no, self.name, self.clip_frames, self._last = clip_no, name, max(clip_frames, 1), 0.0

    def tick(self, i):
        """Call after frame i (0-based) of the current clip."""
        now = time.time()
        i += 1
        if i > self.clip_frames:                    # the video's frame count was wrong or missing: grow it
            self.total += i - self.clip_frames
            self.clip_frames = i
        if self.live:
            if now - self._last < 0.25 and i < self.clip_frames:
                return
            self._last = now
            print("\r" + self._line(i)[:shutil.get_terminal_size().columns - 1].ljust(shutil.get_terminal_size().columns - 1),
                  end="", flush=True)
        else:
            step = max(self.clip_frames // 4, 1)
            if i % step == 0 and i < self.clip_frames:
                print("   " + self._line(i), flush=True)

    def _line(self, i):
        done = self.done_before + i
        rate = done / max(time.time() - self.t0, 1e-6)
        left = max(self.total - done, 0) / rate if done > 5 else float("nan")
        eta = f"{left / 60:.0f} min left" if left == left else "estimating time left"
        return (f"clip {self.clip_no}/{self.n_clips} {self.name}  frame {i}/{self.clip_frames} "
                f"({i / self.clip_frames:.0%})  |  overall {done / self.total:.0%}, {rate:.1f} frames/s, {eta}")

    def end_clip(self):
        self.done_before += self.clip_frames
        if self.live:
            print("\r" + " " * (shutil.get_terminal_size().columns - 1) + "\r", end="")   # clear the live line


def frame_count(path):
    try:
        return sv.VideoInfo.from_video_path(path).total_frames or 0
    except Exception:
        return 0


def analyze_clip(model, role_classifier, path, fallback_anchor, progress=None):
    """Run the pipeline over one clip. Returns the feature row (without clip/match/label), or None
    when there is no whistle to anchor on."""
    fps = sv.VideoInfo.from_video_path(path).fps or 25.0
    role_classifier.reset_votes()
    tracker = stoppage_tracker.StoppageTracker(path, fps, csv_path=None)
    analyzer = pipeline.MatchAnalyzer(model, fps, role_classifier, ball_finder.BallFinder(model), stoppages=tracker)
    frames = []
    for idx, frame in enumerate(sv.get_video_frames_generator(path)):
        analyzer.process_frame(frame, idx)
        frames.append(dict(tracker.frame_ctx[-1], **analyzer.last_cues))
        if progress:
            progress.tick(idx)
    if not frames:
        raise RuntimeError("no frames could be read")
    size = tuple(tracker.frame_size)
    whistles = tracker.whistles

    if whistles:
        lo, hi = stoppage.burst_of(0, whistles)                 # the first burst of whistles in the clip
        guess = stoppage.classify_stoppage(0, whistles, frames, fps, size)
        whistle, anchored, burst = whistles[0], 1, hi - lo + 1
    elif fallback_anchor is not None:
        whistle = {"start": fallback_anchor, "duration": float("nan"), "freq_hz": float("nan"), "loud_db": float("nan")}
        guess, anchored, burst = {"category": "", "confidence": ""}, 0, 0
    else:
        return None
    feats = cue_features.compute_features(frames, whistle, size, fps, burst_size=burst)
    return dict(feats, anchored=anchored, n_whistles=len(whistles), anchor_t=f"{whistle['start']:.2f}",
                rule_category=guess["category"], rule_confidence=guess["confidence"],
                rule_foul=int(guess["category"] in RULE_FOUL))


def main():
    p = argparse.ArgumentParser(description="Measure the cues around the whistle in each labeled clip.")
    p.add_argument("clips_dir")
    p.add_argument("--weights", default="yolo11m.pt")
    p.add_argument("--labels", default=None, help="labels file (default: <clips_dir>/labels.csv)")
    p.add_argument("--out", default=None, help="output table (default: <clips_dir>/cues.csv)")
    p.add_argument("--fast", action="store_true", help="skip the slow tiled ball search")
    p.add_argument("--fallback-anchor", type=float, default=None, metavar="SECONDS",
                   help="for a clip with no detectable whistle, measure around this time instead")
    p.add_argument("--redo", action="store_true", help="recompute clips that are already in the table")
    a = p.parse_args()

    labels_path = a.labels or os.path.join(a.clips_dir, "labels.csv")
    out_path = a.out or os.path.join(a.clips_dir, "cues.csv")
    rows, _ = label_clips.read_rows(labels_path)
    rows = [r for r in rows if r.get("label") and os.path.exists(os.path.join(a.clips_dir, r["clip"]))]
    if not rows:
        sys.exit(f"No labeled clips found via {labels_path}. Label some with label_clips.py first.")
    if a.fast:
        cfg.ENABLE_SLICED_SEARCH = False

    done = {} if a.redo else read_done(out_path)
    todo = [r for r in rows if r["clip"] not in done]
    print(f"{len(rows)} labeled clips, {len(done)} already done, {len(todo)} to do.")
    if not todo:
        print(f"Nothing to do. Table: {out_path}")
        return

    model = YOLO(a.weights)
    by_match = defaultdict(list)
    for r in todo:
        by_match[match_of(r["clip"])].append(r)
    skipped, failed, n = [], [], 0
    counts = {r["clip"]: frame_count(os.path.join(a.clips_dir, r["clip"])) for r in todo}
    progress = Progress(sum(counts.values()), len(todo))
    for match, items in by_match.items():
        print(f"\nMatch '{match}': learning team colors from {len(items)} clip(s)...")
        paths = [os.path.join(a.clips_dir, r["clip"]) for r in items]
        role_classifier = roles.RoleClassifier(model, paths, sample_stride=10, max_samples=120, ask_colors=False)
        for r, path in zip(items, paths):
            n += 1
            progress.start_clip(n, r["clip"], counts[r["clip"]])
            try:
                feats = analyze_clip(model, role_classifier, path, a.fallback_anchor, progress)
            except Exception as exc:                                   # one bad clip must not stop the run
                progress.end_clip()
                failed.append((r["clip"], str(exc)))
                print(f"[{n}/{len(todo)}] {r['clip']}: FAILED ({exc})")
                continue
            progress.end_clip()
            if feats is None:
                skipped.append(r["clip"])
                print(f"[{n}/{len(todo)}] {r['clip']}: no whistle found, left out")
                continue
            done[r["clip"]] = dict(feats, clip=r["clip"], match=match, label=r["label"])
            write_table(out_path, list(done.values()))                 # saved after every clip
            rate = progress.done_before / max(time.time() - progress.t0, 1e-6)
            left = max(progress.total - progress.done_before, 0) / rate
            print(f"[{n}/{len(todo)}] {r['clip']}  {r['label']}  whistle at {feats['anchor_t']}s  "
                  f"rule: {feats['rule_category']}  (about {left / 60:.0f} min left)")

    print(f"\nTable with {len(done)} clips: {out_path}")
    if skipped:
        print(f"{len(skipped)} clips left out (no whistle detected): " + ", ".join(skipped[:5]) + (" ..." if len(skipped) > 5 else ""))
    if failed:
        print(f"{len(failed)} clips failed: " + "; ".join(f"{c} ({e})" for c, e in failed[:3]))
    print("Next: python train_baseline.py " + out_path)


if __name__ == "__main__":
    main()
