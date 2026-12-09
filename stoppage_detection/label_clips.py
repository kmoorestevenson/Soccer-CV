"""
Label video clips: each one plays in a loop and you press a key.

  python label_clips.py clips/              # label the clips in this folder that have no label yet
  python label_clips.py clips/ --relabel    # go through everything again

Put your clips in one folder (sub-folders are fine, e.g. one per match). The labels are written to
clips/labels.csv - one row per clip - as soon as you press the key, so you can quit any time and
carry on later. Add more clips to the folder and run it again: only the new ones are offered.

Keys (the label keys come from LABELS in config.py):
  1 foul   2 offside   3 injury_no_foul   4 period_end   5 other_stoppage   6 not_a_stoppage
  u  undo (back to the previous clip, its label is cleared)      s  skip (comes back next time)
  space  pause / resume     [ and ]  slower / faster     r  restart the clip     q  save and quit

Needs a screen and a regular opencv-python (not opencv-python-headless).
"""
import argparse
import csv
import os
import re
import sys
from pathlib import Path

import cv2

import config as cfg

WINDOW = "label clips"
SPEEDS = [0.25, 0.5, 1.0, 1.5, 2.0]
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
COLUMNS = ["clip", "label", "notes"]      # other columns you add to labels.csv are kept as they are


# --------------------------------------------------------------------- labels.csv
def read_rows(csv_path):
    if not os.path.exists(csv_path):
        return [], []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader), list(reader.fieldnames or [])


def write_rows(csv_path, rows, fieldnames):
    tmp = csv_path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in fieldnames})
    os.replace(tmp, csv_path)            # a crash mid-write never loses your labels


def natural_key(text):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", text)]


def find_clips(folder):
    """Video files in the folder (and its sub-folders), as paths relative to the folder."""
    found = [p.relative_to(folder).as_posix() for p in Path(folder).rglob("*")
             if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
    return sorted(found, key=natural_key)


def sync_rows(folder, csv_path):
    """labels.csv rows for every clip in the folder. Existing rows (and any extra columns you added)
    are kept; clips that are not listed yet are added with an empty label."""
    rows, fields = read_rows(csv_path)
    fields = fields + [c for c in COLUMNS if c not in fields]
    known = {r["clip"] for r in rows}
    for clip in find_clips(folder):
        if clip not in known:
            rows.append({"clip": clip, "label": "", "notes": ""})
    return rows, fields


# --------------------------------------------------------------------- the window
def put_text(img, text, org, scale=0.6, color=(255, 255, 255)):
    """Text on a dark backing box (readable on any background, and renders the same in every OpenCV version)."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 4, y - th - 4), (x + tw + 4, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def legend_lines(width):
    """The label keys, wrapped to fit the frame width."""
    lines, line = [], ""
    for key, name in cfg.LABELS.items():
        item = f"{key} {name}   "
        if line and (len(line) + len(item)) * 11 > width:
            lines.append(line)
            line = ""
        line += item
    lines.append(line)
    lines.append("u undo   s skip   space pause   [ ] speed   r restart   q quit")
    return lines


def draw_overlay(frame, row, position, total, speed, paused):
    h, w = frame.shape[:2]
    out = frame.copy()
    put_text(out, f"clip {position}/{total}   {row['clip']}", (10, 24))
    if row.get("label"):
        put_text(out, f"current label: {row['label']}", (10, 50), color=(0, 255, 255))
    put_text(out, f"{'PAUSED  ' if paused else ''}speed x{speed}", (w - 200, 24))
    lines = legend_lines(w)
    for k, text in enumerate(lines):
        put_text(out, text, (10, h - 12 - 24 * (len(lines) - 1 - k)), 0.55)
    return out


def play(row, folder, position, total):
    """Play one clip in a loop until a key decides what to do.
    Returns ("label", name) | ("undo",) | ("skip",) | ("quit",)."""
    cap = cv2.VideoCapture(os.path.join(folder, row["clip"]))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    speed_i, paused, failures, last = 2, False, 0, None
    try:
        while True:
            if not paused or last is None:
                ok, frame = cap.read()
                if not ok:
                    failures += 1
                    if failures > 3:
                        print(f"  cannot play {row['clip']}")
                        return ("skip",)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)          # end of the clip: loop
                    continue
                failures, last = 0, frame
            cv2.imshow(WINDOW, draw_overlay(last, row, position, total, SPEEDS[speed_i], paused))
            key = cv2.waitKey(max(int(1000 / fps / SPEEDS[speed_i]), 1) if not paused else 50) & 0xFF
            if key == 255:                       # no key pressed (waitKey returned -1)
                continue
            ch = chr(key) if 0 < key < 128 else ""
            if ch in cfg.LABELS:
                return ("label", cfg.LABELS[ch])
            if ch == "u":
                return ("undo",)
            if ch == "s":
                return ("skip",)
            if ch == "q" or key == 27:
                return ("quit",)
            if ch == " ":
                paused = not paused
            elif ch == "[":
                speed_i = max(speed_i - 1, 0)
            elif ch == "]":
                speed_i = min(speed_i + 1, len(SPEEDS) - 1)
            elif ch == "r":
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                last, paused = None, False
    finally:
        cap.release()


def summary(rows):
    done = [r for r in rows if r.get("label")]
    counts = {}
    for r in done:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    print(f"\n{len(done)} of {len(rows)} clips labeled.")
    for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {name:16s} {n}")


def main():
    p = argparse.ArgumentParser(description="Label video clips with single key presses.")
    p.add_argument("clips_dir", help="folder with your clips (sub-folders are fine)")
    p.add_argument("--relabel", action="store_true", help="go through already labeled clips too")
    a = p.parse_args()

    if not os.path.isdir(a.clips_dir):
        sys.exit(f"'{a.clips_dir}' is not a folder.")
    csv_path = os.path.join(a.clips_dir, "labels.csv")
    rows, fields = sync_rows(a.clips_dir, csv_path)
    if not rows:
        sys.exit(f"No video clips found in {a.clips_dir} (looked for {', '.join(sorted(VIDEO_EXTENSIONS))}).")
    missing = [r["clip"] for r in rows if not os.path.exists(os.path.join(a.clips_dir, r["clip"]))]
    if missing:
        print(f"Note: {len(missing)} clip(s) in labels.csv are no longer in the folder and are skipped: "
              + ", ".join(missing[:3]) + (" ..." if len(missing) > 3 else ""))
    queue = [i for i, r in enumerate(rows) if r["clip"] not in missing and (a.relabel or not r.get("label"))]
    write_rows(csv_path, rows, fields)                   # new clips are listed right away
    if not queue:
        print("Everything is labeled.")
        summary(rows)
        return
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    except cv2.error:
        sys.exit("Could not open a window. Run this on your own computer (it needs a screen), "
                 "with a normal opencv-python, not opencv-python-headless.")

    print(f"{len(queue)} clips to label. Keys: " + ", ".join(f"{k}={v}" for k, v in cfg.LABELS.items())
          + ", u=undo, s=skip, q=quit")
    pos = 0
    while pos < len(queue):
        row = rows[queue[pos]]
        action = play(row, a.clips_dir, pos + 1, len(queue))
        if action[0] == "label":
            row["label"] = action[1]
            write_rows(csv_path, rows, fields)           # saved on every key press
            pos += 1
        elif action[0] == "skip":
            pos += 1
        elif action[0] == "undo":
            if pos > 0:
                pos -= 1
                rows[queue[pos]]["label"] = ""
                write_rows(csv_path, rows, fields)
        else:
            break
    cv2.destroyAllWindows()
    summary(rows)


if __name__ == "__main__":
    main()
