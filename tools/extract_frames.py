"""Turn match clips into still images for fine-tuning the YOLO model (weights.pt).

Samples one frame every --every seconds from each clip, skips frames that look almost the same as the last one kept
(camera parked on a dead ball), and writes a YOLO-format dataset:

    OUT/
      images/train/<clip>_f000123.jpg     full-resolution JPEGs
      images/val/...                      the last --val-frac of each clip (whole time block, so near-identical
                                          neighbouring frames never land on both sides of the split)
      labels/train/<clip>_f000123.txt     only with --prelabel: the current model's guesses, to correct, not trust
      labels/val/...
      data.yaml                           class names: with --prelabel the model's own, in its own order;
                                          otherwise 0 GoalKeeper, 1 Players, 2 Referee, 3 ball (same as weights.pt)
      frames.csv                          clip, frame number, time, split, and pre-label counts per image

The pre-labels are a starting point for a labeling tool that imports YOLO format (CVAT, Label Studio, Roboflow):
fix the boxes there, export YOLO again, then train with
    yolo detect train model=weights.pt data=OUT/data.yaml imgsz=1280

Usage:
    python tools/extract_frames.py clip-2.mp4 clip-3.mp4 --out frames/            # images only
    python tools/extract_frames.py clips/*.mp4 --out frames/ --prelabel weights.pt  # images + model's boxes
Requires: opencv-python numpy (ultralytics too for --prelabel)
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES = ["GoalKeeper", "Players", "Referee", "ball"]  # without --prelabel; same as weights.pt


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="dataset folder to create")
    ap.add_argument("--every", type=float, default=0.5, help="seconds between sampled frames (default 0.5)")
    ap.add_argument("--min-change", type=float, default=4.0,
                    help="skip a frame if its mean grey-level difference from the last kept frame is below this "
                         "(0-255 scale; 0 keeps everything; default 4)")
    ap.add_argument("--val-frac", type=float, default=0.2, help="share of each clip (its end) used for validation")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality")
    ap.add_argument("--prelabel", type=Path, metavar="WEIGHTS", help="also write the model's boxes as YOLO labels")
    ap.add_argument("--imgsz", type=int, default=1280, help="inference size for --prelabel (default 1280)")
    ap.add_argument("--conf", type=float, default=0.30, help="pre-label confidence for people")
    ap.add_argument("--ball-conf", type=float, default=0.15, help="pre-label confidence for the ball")
    return ap.parse_args()


def thumb(frame):
    """Small greyscale copy for the near-duplicate check."""
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)


def yolo_lines(result, names, conf, ball_conf):
    """The model's boxes as YOLO label lines, plus how many of each class. names: class names in the model's order."""
    lines, counts = [], [0] * len(names)
    boxes = result.boxes
    for cls, c, xywhn in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xywhn.tolist()):
        cls = int(cls)
        if c < (ball_conf if "ball" in names[cls].lower() else conf):
            continue
        lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in xywhn))
        counts[cls] += 1
    return lines, counts


def main():
    a = parse_args()
    model, names = None, CLASS_NAMES
    if a.prelabel:
        from ultralytics import YOLO
        model = YOLO(str(a.prelabel))
        names = [str(model.names[i]) for i in range(len(model.names))]
    for split in ("train", "val"):
        (a.out / "images" / split).mkdir(parents=True, exist_ok=True)
        if model:
            (a.out / "labels" / split).mkdir(parents=True, exist_ok=True)

    rows = []
    for video in a.videos:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            sys.exit(f"cannot open {video}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, round(a.every * fps))
        val_from = int(n * (1 - a.val_frac))
        last, kept, skipped = None, 0, 0
        for idx in range(n):
            if not cap.grab():  # decode every frame in order; seeking is far slower on long-GOP camera files
                break
            if idx % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            t = thumb(frame)
            if last is not None and a.min_change > 0 and cv2.absdiff(t, last).mean() < a.min_change:
                skipped += 1
                continue
            last = t
            split = "val" if idx >= val_from else "train"
            name = f"{video.stem}_f{idx:06d}"
            cv2.imwrite(str(a.out / "images" / split / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
            row = {"image": f"images/{split}/{name}.jpg", "clip": video.name, "frame": idx,
                   "time_s": round(idx / fps, 2), "split": split}
            if model:
                res = model.predict(frame, imgsz=a.imgsz, conf=min(a.conf, a.ball_conf), verbose=False)[0]
                lines, counts = yolo_lines(res, names, a.conf, a.ball_conf)
                (a.out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                row.update({f"n_{c}": k for c, k in zip(names, counts)})
            rows.append(row)
            kept += 1
        cap.release()
        print(f"{video.name}: kept {kept} frames, skipped {skipped} near-duplicates")

    (a.out / "data.yaml").write_text(
        "train: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(names)))
    if rows:
        with open(a.out / "frames.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(rows)} images -> {a.out}")


if __name__ == "__main__":
    main()
