"""
Ball bookkeeping that sits on top of the detector.

  BallTrack     follows the ball over time. When the detector loses it, a constant-velocity
                model (with a little friction) carries the position forward for a short while,
                so the search crop and the video overlay keep following the ball. It also
                checks whether the ball was heading out of the frame when it vanished.
                Predicted positions are NEVER counted as detections.
  SuspectSaver  saves raw frames worth labeling later (long misses, and low-confidence
                detections sitting on a player's feet, i.e. possible cleat mix-ups).
  write_report  coverage numbers + CSVs, so you can see how well the detector really does.

The exit check assumes a FIXED camera. On a panning broadcast view the ball can leave the
frame because the camera moved, so treat "left the frame" there as a weaker hint.
"""
import csv
import os

import cv2
import numpy as np

# ------------------------------------------------------------------ gap bridging
BRIDGE_MAX_FRAMES = 15      # carry the ball through at most this many missed frames
VELOCITY_POINTS = 4         # real detections used to estimate the speed ...
VELOCITY_MAX_AGE = 6        # ... only those from the last few frames before the loss
FRICTION = 0.97             # the predicted speed decays by this factor each frame
MAX_SPEED_PX = 60.0         # clamp on the estimated speed (px per frame): rejects a bad pair of detections

# ---------------------------------------------------------------- left the frame?
EXIT_LOOKAHEAD = 25         # does the trajectory cross the frame edge within this many frames?
EXIT_MIN_SPEED = 3.0        # ... and was the ball moving at least this fast (px per frame)?
EXIT_MIN_GAP = 6            # declare "left the frame" once the ball has been missing this many frames

# ------------------------------------------------------------ frames worth labeling
MISS_SAVE_AT = 20           # save a frame when a gap (not explained by an exit) reaches this length
FOOT_CONF_MAX = 0.60        # a detection on a player's foot is suspect only below this confidence
FOOT_ZONE = 0.18            # "foot" = the bottom share of a person box
SAVE_MAX_PER_KIND = 30
SAVE_MIN_SPACING = 15       # frames between two saved frames of the same kind


def _decay_sum(k, f=FRICTION):
    """Distance travelled in k frames per unit of initial speed, with friction."""
    return f * (1 - f ** k) / (1 - f) if k > 0 else 0.0


class BallTrack:
    def __init__(self, frame_size):
        self.W, self.H = frame_size
        self.pts = []                 # recent real detections: (idx, x, y)
        self.last_idx = None
        self.last_xy = None
        self.v = None                 # (vx, vy) px/frame, fixed when a gap opens
        self.exit_side = None         # side the trajectory leaves through, or None
        self.gap_start = None
        self.log = []                 # per frame: (idx, status, src, conf, x, y, exit)
        self.gaps = []                # closed gaps: dicts

    # -------------------------------------------------------------- velocity / exit
    def _estimate_velocity(self):
        pts = [p for p in self.pts[-VELOCITY_POINTS:] if self.last_idx - p[0] <= VELOCITY_MAX_AGE]
        if len(pts) < 2:
            return (0.0, 0.0)         # a single sighting: assume the ball stays put
        t = np.array([p[0] for p in pts], float)
        vx = float(np.polyfit(t, [p[1] for p in pts], 1)[0])
        vy = float(np.polyfit(t, [p[2] for p in pts], 1)[0])
        speed = float(np.hypot(vx, vy))
        if speed > MAX_SPEED_PX:
            vx, vy = vx * MAX_SPEED_PX / speed, vy * MAX_SPEED_PX / speed
        return (vx, vy)

    def _predict(self, k):
        s = _decay_sum(k)
        return (self.last_xy[0] + self.v[0] * s, self.last_xy[1] + self.v[1] * s)

    def _exit_side_of_trajectory(self):
        if np.hypot(*self.v) < EXIT_MIN_SPEED:
            return None
        for k in range(1, EXIT_LOOKAHEAD + 1):
            x, y = self._predict(k)
            if x < 0:
                return "left"
            if x > self.W:
                return "right"
            if y < 0:
                return "top"
            if y > self.H:
                return "bottom"
        return None

    def _inside(self, xy):
        return 0 <= xy[0] <= self.W and 0 <= xy[1] <= self.H

    # ------------------------------------------------------------------- per frame
    def update(self, idx, xy, conf=None, src=None):
        """Call once per frame with the accepted ball centre (or None).
        Returns {"status": real|predicted|missing, "xy", "exit", "gap", "src", "conf"}."""
        if xy is not None:
            xy = (float(xy[0]), float(xy[1]))
            if self.gap_start is not None:
                self._close_gap(idx, xy)
            self.pts.append((idx, xy[0], xy[1]))
            self.pts = self.pts[-VELOCITY_POINTS:]
            self.last_idx, self.last_xy, self.v, self.exit_side = idx, xy, None, None
            self.log.append((idx, "real", src, conf, xy[0], xy[1], None))
            return {"status": "real", "xy": xy, "exit": None, "gap": 0, "src": src, "conf": conf}

        if self.gap_start is None:                      # a gap opens
            self.gap_start = idx
            if self.last_idx is not None:
                self.v = self._estimate_velocity()
                self.exit_side = self._exit_side_of_trajectory()
        if self.last_idx is None:                       # the ball has not been seen yet
            self.log.append((idx, "missing", None, None, None, None, None))
            return {"status": "missing", "xy": None, "exit": None, "gap": idx - self.gap_start + 1,
                    "src": None, "conf": None}

        k = idx - self.last_idx
        pos = self._predict(k)
        exit_now = self.exit_side if (self.exit_side and k >= EXIT_MIN_GAP) else None
        if k <= BRIDGE_MAX_FRAMES and self._inside(pos) and exit_now is None:
            self.log.append((idx, "predicted", None, None, pos[0], pos[1], None))
            return {"status": "predicted", "xy": pos, "exit": None, "gap": k, "src": None, "conf": None}
        self.log.append((idx, "missing", None, None, None, None, exit_now))
        return {"status": "missing", "xy": None, "exit": exit_now, "gap": k, "src": None, "conf": None,
                "last": self.last_xy}

    def _close_gap(self, idx, xy):
        length = idx - self.gap_start
        gap = {"start": self.gap_start, "end": idx - 1, "length": length, "exit": None,
               "bridged": min(length, BRIDGE_MAX_FRAMES), "error_px": None}
        if self.last_idx is not None:
            k = idx - self.last_idx
            if self.exit_side and k - 1 >= EXIT_MIN_GAP:
                gap["exit"] = self.exit_side
            if k - 1 <= BRIDGE_MAX_FRAMES:              # how far off was the prediction when the ball came back?
                p = self._predict(k)
                gap["error_px"] = float(np.hypot(p[0] - xy[0], p[1] - xy[1]))
        self.gaps.append(gap)
        self.gap_start = None

    def finish(self, last_idx):
        """Close a gap that is still open at the end of the video."""
        if self.gap_start is not None:
            length = last_idx + 1 - self.gap_start
            ex = self.exit_side if (self.exit_side and self.last_idx is not None
                                    and last_idx - self.last_idx >= EXIT_MIN_GAP) else None
            self.gaps.append({"start": self.gap_start, "end": last_idx, "length": length, "exit": ex,
                              "bridged": min(length, BRIDGE_MAX_FRAMES), "error_px": None})
            self.gap_start = None


# --------------------------------------------------------------------- drawing
def draw_predicted(frame, xy, gap, color=(255, 255, 0)):
    """Dashed circle + small cross: 'the ball is probably about here' (not a detection)."""
    x, y = int(xy[0]), int(xy[1])
    r = 14 + 2 * gap
    for a in range(0, 360, 40):
        cv2.ellipse(frame, (x, y), (r, r), 0, a, a + 20, color, 2, cv2.LINE_AA)
    cv2.drawMarker(frame, (x, y), color, cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)
    label = "ball? (predicted)"
    cv2.putText(frame, label, (x - 50, y - r - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, label, (x - 50, y - r - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------- frames worth labeling
class SuspectSaver:
    """Saves raw frames (no overlay) to label later; the likely ball position goes in saved_frames.csv."""

    def __init__(self, out_dir, fps):
        self.dir, self.fps = out_dir, fps
        os.makedirs(out_dir, exist_ok=True)
        self.rows = []
        self.last = {}
        self.count = {"miss": 0, "foot": 0}

    @staticmethod
    def on_foot(xy, boxes):
        for b in boxes:
            h = b[3] - b[1]
            pad = 0.15 * (b[2] - b[0])
            if b[0] - pad <= xy[0] <= b[2] + pad and b[3] - FOOT_ZONE * h <= xy[1] <= b[3] + 0.05 * h:
                return True
        return False

    def _save(self, kind, idx, frame, xy, conf):
        if self.count[kind] >= SAVE_MAX_PER_KIND or idx - self.last.get(kind, -10 ** 9) < SAVE_MIN_SPACING:
            return
        name = f"{kind}_{idx:06d}.jpg"
        cv2.imwrite(os.path.join(self.dir, name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.rows.append([name, kind, idx, f"{idx / self.fps:.2f}",
                          "" if xy is None else f"{xy[0]:.0f}", "" if xy is None else f"{xy[1]:.0f}",
                          "" if conf is None else f"{conf:.2f}"])
        self.last[kind] = idx
        self.count[kind] += 1

    def update(self, idx, frame, state, people_boxes):
        if state["status"] == "real":
            if state["conf"] is not None and state["conf"] < FOOT_CONF_MAX and self.on_foot(state["xy"], people_boxes):
                self._save("foot", idx, frame, state["xy"], state["conf"])
        elif state["gap"] == MISS_SAVE_AT and state["exit"] is None:
            self._save("miss", idx, frame, state.get("last"), None)   # hint = where the ball was last seen

    def finish(self):
        with open(os.path.join(self.dir, "saved_frames.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "kind", "frame", "t_s", "ball_x_hint", "ball_y_hint", "conf"])
            w.writerows(self.rows)


# ------------------------------------------------------------------------ report
def _hms(sec):
    m, s = divmod(sec, 60)
    return f"{int(m)}:{s:04.1f}"


def summarize(track, fps):
    """Plain-text coverage summary plus the per-window table rows."""
    log = track.log
    n = len(log)
    if n == 0:
        return "No frames were processed.", []
    real = sum(1 for e in log if e[1] == "real")
    pred = sum(1 for e in log if e[1] == "predicted")
    miss = n - real - pred
    srcs = {}
    for e in log:
        if e[1] == "real":
            srcs[e[2]] = srcs.get(e[2], 0) + 1
    lines = [f"Ball coverage over {n} frames ({n / fps:.1f} s):",
             f"  detected   {real / n:6.1%}   ({real} frames)",
             f"  predicted  {pred / n:6.1%}   (bridged through short gaps; NOT counted as detected)",
             f"  missing    {miss / n:6.1%}"]
    if srcs:
        lines.append("  found by   " + ", ".join(f"{k} {v / real:.0%}" for k, v in sorted(srcs.items(), key=lambda kv: -kv[1])))
    gaps = sorted(track.gaps, key=lambda g: -g["length"])
    if gaps:
        lines.append("  longest gaps:")
        for g in gaps[:5]:
            tag = f", ball left the frame ({g['exit']} edge)" if g["exit"] else ""
            lines.append(f"    {_hms(g['start'] / fps)} - {_hms((g['end'] + 1) / fps)}  {g['length'] / fps:5.1f} s{tag}")
        exits = sum(1 for g in track.gaps if g["exit"])
        errs = [g["error_px"] for g in track.gaps if g["error_px"] is not None]
        lines.append(f"  {len(track.gaps)} gaps, {exits} of them look like the ball leaving the frame")
        if errs:
            lines.append(f"  when the ball came back after a short gap, the prediction was off by a median "
                         f"{np.median(errs):.0f} px (max {max(errs):.0f}) over {len(errs)} gaps")
    # per-window table
    bucket = 60.0 if n / fps >= 180 else 10.0
    per = int(round(bucket * fps))
    rows = []
    for w0 in range(0, n, per):
        seg = log[w0:w0 + per]
        r = sum(1 for e in seg if e[1] == "real")
        p = sum(1 for e in seg if e[1] == "predicted")
        run = best = 0
        for e in seg:
            run = run + 1 if e[1] != "real" else 0
            best = max(best, run)
        rows.append([f"{_hms(w0 / fps)}", len(seg), r / len(seg), p / len(seg), 1 - (r + p) / len(seg), best / fps])
    lines.append(f"  per {int(bucket)} s:   window   detected  predicted  missing  longest gap")
    for rw in rows:
        lines.append(f"              {rw[0]:>8}  {rw[2]:8.0%}  {rw[3]:9.0%}  {rw[4]:7.0%}  {rw[5]:8.1f} s")
    lines.append("  (A ball that is really out of the frame counts as missing, so 100% is not the goal; "
                 "compare against what you can see in the video.)")
    return "\n".join(lines), rows


def write_report(track, out_dir, fps):
    """Write ball_frames.csv, ball_gaps.csv, ball_windows.csv, ball_summary.txt into out_dir; return the text."""
    os.makedirs(out_dir, exist_ok=True)
    text, rows = summarize(track, fps)
    with open(os.path.join(out_dir, "ball_frames.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t_s", "status", "found_by", "conf", "x", "y", "left_frame"])
        for idx, status, src, conf, x, y, ex in track.log:
            w.writerow([idx, f"{idx / fps:.3f}", status, src or "", "" if conf is None else f"{conf:.2f}",
                        "" if x is None else f"{x:.0f}", "" if y is None else f"{y:.0f}", ex or ""])
    with open(os.path.join(out_dir, "ball_gaps.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["start_s", "end_s", "frames", "duration_s", "left_frame", "bridged_frames", "prediction_error_px"])
        for g in track.gaps:
            w.writerow([f"{g['start'] / fps:.2f}", f"{(g['end'] + 1) / fps:.2f}", g["length"],
                        f"{g['length'] / fps:.2f}", g["exit"] or "", g["bridged"],
                        "" if g["error_px"] is None else f"{g['error_px']:.0f}"])
    with open(os.path.join(out_dir, "ball_windows.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["window_start", "frames", "detected", "predicted", "missing", "longest_gap_s"])
        for r in rows:
            w.writerow([r[0], r[1], f"{r[2]:.3f}", f"{r[3]:.3f}", f"{r[4]:.3f}", f"{r[5]:.2f}"])
    with open(os.path.join(out_dir, "ball_summary.txt"), "w") as fh:
        fh.write(text + "\n")
    return text
