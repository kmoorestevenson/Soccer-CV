"""
Pick one person before the analysis, then follow that person through the clip.

  pick_person(...)   shows a frame with every detected person numbered; the user clicks
                     one (or types its number). Works with a window, or without a display
                     by saving a preview image and asking for the number in the terminal.
  TargetTracker      follows the chosen person frame by frame. If the tracker hands the
                     person a new ID, or they are hidden for a while, it finds them again
                     using position + jersey/shorts colors. Also records speed, distance
                     and a CSV with one row per frame.

Used by minimal_metrics.py (run it with --track-person).
"""
import csv
import os
import sys
from collections import deque

import cv2
import numpy as np

TARGET_BGR = (0, 140, 255)          # orange: highlight color for the chosen person
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ------------------------------------------------------------------ small helpers
def feet_of(box):
    return np.array([(box[0] + box[2]) / 2.0, float(box[3])])


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _median_lab(crop):
    """Median color of a crop in Lab, ignoring green pitch pixels."""
    if crop is None or crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] > 35) & (hsv[:, 0] < 85) & (hsv[:, 1] > 60)
    px = crop.reshape(-1, 3)[~grass]
    if len(px) < 10:
        px = crop.reshape(-1, 3)
    bgr = np.median(px, axis=0)
    return cv2.cvtColor(np.uint8([[np.clip(bgr, 0, 255)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


def appearance(frame, box):
    """6 numbers describing what a person wears: median Lab color of the shirt and of the
    shorts. Returns None when the box is too small to read."""
    x1, y1, x2, y2 = (int(v) for v in box)
    h, w = y2 - y1, x2 - x1
    if h < 12 or w < 5:
        return None
    H, W = frame.shape[:2]

    def crop(f0, f1):
        return frame[max(y1 + int(f0 * h), 0):min(y1 + int(f1 * h), H),
                     max(x1 + int(0.2 * w), 0):min(x2 - int(0.2 * w), W)]

    top, bottom = _median_lab(crop(0.15, 0.45)), _median_lab(crop(0.50, 0.72))
    if top is None or bottom is None:
        return None
    return np.concatenate([top, bottom])


def appearance_distance(a, b):
    """Average Lab distance of shirt and shorts (about 0-15 same person, 40+ different kit)."""
    if a is None or b is None:
        return None
    return 0.5 * (float(np.linalg.norm(a[:3] - b[:3])) + float(np.linalg.norm(a[3:] - b[3:])))


# ============================================================ picking the person
def _order(boxes):
    """Left-to-right order, so the numbers on screen are stable and easy to read."""
    return np.argsort((boxes[:, 0] + boxes[:, 2]) / 2) if len(boxes) else np.array([], int)


def _box_at(boxes, point):
    """Index of the smallest box containing the point (so a person in front wins), or None."""
    px, py = point
    best, best_area = None, None
    for j, b in enumerate(boxes):
        if b[0] <= px <= b[2] and b[1] <= py <= b[3]:
            area = (b[2] - b[0]) * (b[3] - b[1])
            if best is None or area < best_area:
                best, best_area = j, area
    return best


def _draw_candidates(frame, boxes, order, selected=None, banner=None):
    out = frame.copy()
    for k, j in enumerate(order, 1):
        x1, y1, x2, y2 = (int(v) for v in boxes[j])
        col = TARGET_BGR if j == selected else (255, 255, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 0), 4)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        text = str(k)
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.8, 2)
        ty = max(y1, th + 10)
        cv2.rectangle(out, (x1, ty - th - 10), (x1 + tw + 10, ty), col, -1)
        cv2.putText(out, text, (x1 + 5, ty - 5), FONT, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    if banner:
        (tw, th), _ = cv2.getTextSize(banner, FONT, 0.6, 2)
        cv2.rectangle(out, (0, 0), (min(tw + 20, out.shape[1]), th + 18), (20, 20, 20), -1)
        cv2.putText(out, banner, (10, th + 8), FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _can_show_windows():
    return (sys.platform in ("win32", "darwin")
            or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")))


def pick_person(source, detect_fn, start_time=0.0, click_point=None, use_window=None,
                preview_path="pick_preview.png"):
    """Let the user choose the person to track.

    detect_fn(frame) -> (N, 4) array of person boxes (x1, y1, x2, y2).
    start_time       which moment of the video to show first (seconds).
    click_point      (x, y) in pixels: pick the person at that point without any UI.
    use_window       True / False to force a window / the terminal prompt (None = automatic).

    Returns (frame_index, box, appearance) or None if the user cancelled.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open '{source}'.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10 ** 9

    def read(i):
        i = int(np.clip(i, 0, total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        return (i, fr) if ok else (None, None)

    def detect(fr):
        return np.asarray(detect_fn(fr), float).reshape(-1, 4)

    start = int(round(start_time * fps))
    try:
        if click_point is not None:
            i, fr = read(start)
            if fr is None:
                sys.exit(f"No frame at {start_time:.1f} s.")
            boxes = detect(fr)
            j = _box_at(boxes, click_point)
            if j is None:
                sys.exit(f"No person found at {tuple(click_point)} in the frame at {start_time:.1f} s.")
            return i, boxes[j], appearance(fr, boxes[j])

        if use_window is None:
            use_window = _can_show_windows()
        if use_window:
            try:
                return _pick_with_window(read, detect, start, fps)
            except cv2.error:
                print("Could not open a window here; falling back to the terminal prompt.")
        return _pick_with_prompt(read, detect, start, fps, preview_path)
    finally:
        cap.release()


def _pick_with_window(read, detect, start, fps, max_width=1280):
    win = "Pick the person to track"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    state = {"click": None, "scale": 1.0}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x / state["scale"], y / state["scale"])

    cv2.setMouseCallback(win, on_mouse)
    steps = {ord("d"): 1, ord("a"): -1, ord("w"): 10, ord("s"): -10}   # seconds
    cur, selected = start, None
    i, fr = read(cur)
    boxes = detect(fr) if fr is not None else np.zeros((0, 4))
    try:
        while True:
            if fr is None:
                return None
            order = _order(boxes)
            banner = (f"{i / fps:.1f}s  |  click a person (or press its number), Enter = confirm  |  "
                      f"a/d = -/+1s   s/w = -/+10s   Esc = cancel")
            img = _draw_candidates(fr, boxes, order, selected, banner)
            state["scale"] = min(1.0, max_width / img.shape[1])
            if state["scale"] < 1.0:
                img = cv2.resize(img, None, fx=state["scale"], fy=state["scale"])
            cv2.imshow(win, img)
            k = cv2.waitKey(40) & 0xFF
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if state["click"] is not None:
                j = _box_at(boxes, state["click"])
                state["click"] = None
                if j is not None:
                    selected = j
            if k in (13, 32) and selected is not None:                  # Enter / Space
                return i, boxes[selected], appearance(fr, boxes[selected])
            if k in (27, ord("q")):
                return None
            if ord("1") <= k <= ord("9") and k - ord("0") <= len(order):
                selected = int(order[k - ord("0") - 1])
            if k in steps:
                cur = i + int(round(steps[k] * fps))
                ni, nfr = read(cur)
                if nfr is not None:
                    i, fr, selected = ni, nfr, None
                    boxes = detect(fr)
    finally:
        cv2.destroyWindow(win)


def _pick_with_prompt(read, detect, start, fps, preview_path):
    cur = start
    while True:
        i, fr = read(cur)
        if fr is None:
            print("No frame at that time.")
            return None
        boxes = detect(fr)
        order = _order(boxes)
        cv2.imwrite(preview_path, _draw_candidates(fr, boxes, order, None, f"{i / fps:.1f}s"))
        print(f"\nFrame {i} ({i / fps:.1f} s): {len(boxes)} people. "
              f"Open {os.path.abspath(preview_path)} to see the numbers.")
        if len(boxes) == 0:
            print("No people detected in this frame.")
        try:
            ans = input("Person number to track | +/- = 1 s later/earlier | ++/-- = 10 s | "
                        "t <sec> = jump to a time | q = cancel: ").strip().lower()
        except EOFError:
            return None
        if ans in ("q", "quit", ""):
            if ans == "":
                continue
            return None
        steps = {"+": 1, "-": -1, "++": 10, "--": -10}
        if ans in steps:
            cur = i + int(round(steps[ans] * fps))
        elif ans.startswith("t "):
            try:
                cur = int(round(float(ans[2:]) * fps))
            except ValueError:
                print("Use: t 12.5")
        elif ans.isdigit() and 1 <= int(ans) <= len(boxes):
            box = boxes[order[int(ans) - 1]]
            return i, box, appearance(fr, box)
        else:
            print(f"'{ans}' is not valid here (people are numbered 1-{len(boxes)}).")


# ============================================================ following the person
class TargetTracker:
    """Follows the chosen person and records metrics.

    Each frame, call update(...) with the people found in it. The tracker keeps hold of
    the person's tracker ID; if that ID disappears (person hidden, or the tracker gave
    them a new ID) it looks for the person again, using where they were last seen and
    how they are dressed, and says so in `status`.
    """

    JUMP_HEIGHTS = 1.5       # the locked track may not move farther than this many body heights/frame
    APP_SWAP = 45.0          # a locked track dressed this differently is treated as a swap
    APP_MAX = 35.0           # a candidate must look this similar to be re-acquired ...
    APP_STRICT = 22.0        # ... and this similar once the last position is no longer trusted
    RADIUS_BASE = 0.5        # re-acquire search radius (body heights) around where the person should be ...
    RADIUS_ACCEL = 1.1       # ... plus this x t^2 (t = seconds lost): how far a player can stray from a
                             #     straight-line guess, ~0.5 * 4 m/s^2 acceleration / 1.8 m body height ...
    RADIUS_MAX = 6.0         # ... up to this
    MAX_SPEED_H = 0.25       # cap on the motion estimate used to predict the position, heights/frame
    PREDICT_MAX_FRAMES = 30  # stop extrapolating the motion after this many lost frames
    POSITION_TRUST_S = 3.0   # after this long lost, search the whole frame by appearance only
    START_IOU = 0.3          # overlap needed to lock onto the picked box
    TEMPLATE_ALPHA = 0.05    # how fast the remembered clothing colors adapt

    def __init__(self, fps, px_per_m, start_idx, pick_box, pick_app, speed_window=5,
                 trail_len=60, max_kmh=45.0):
        self.fps, self.px_per_m, self.start_idx = fps, px_per_m, int(start_idx)
        self.max_kmh = max_kmh
        self.template = None if pick_app is None else np.asarray(pick_app, np.float32)
        self.last_box = np.asarray(pick_box, float)
        self.last_feet = feet_of(self.last_box)
        self.last_h = float(self.last_box[3] - self.last_box[1])
        self.vel = np.zeros(2)                  # recent motion of the feet, px per frame
        self.prev_tids = set()                  # other tracker IDs on screen when the target was last followed
        self.uncertain = False                  # was the latest re-acquisition a doubtful one?
        self.tid = None
        self.lost = 0
        self.status = "waiting"
        self.current_box = None
        self.trail = deque(maxlen=trail_len)
        self.pos_hist = deque(maxlen=speed_window + 1)
        self.prev_idx = None
        self.speed = 0.0
        self.distance = 0.0
        self.top_speed = 0.0
        self.speeds = []
        self.frames = self.tracked = self.reacquired = self.ambiguous = 0
        self.records = []
        self._ambiguous = False

    # ---- public --------------------------------------------------------------
    def active(self, idx):
        return idx >= self.start_idx

    def update(self, idx, boxes, tids, appear_fn=None):
        """Returns the index (into boxes) of the target this frame, or None if not found.
        appear_fn(i) -> appearance vector for boxes[i]; only called when needed."""
        if idx < self.start_idx:
            return None
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        tids = np.asarray([] if tids is None else tids).astype(int)
        cache = {}

        def app(i):
            if i not in cache:
                cache[i] = appear_fn(i) if appear_fn else None
            return cache[i]

        self.frames += 1
        chosen, status, self._ambiguous = None, "lost", False

        if self.tid is not None and len(boxes):                          # 1) still following
            hits = np.flatnonzero(tids == self.tid)
            if hits.size and self._plausible(boxes[hits[0]], app(int(hits[0]))):
                chosen, status = int(hits[0]), "tracked"

        if chosen is None and len(boxes):                                # 2) first lock / re-acquire
            if self.tid is None:
                ious = [iou(self.last_box, b) for b in boxes]
                j = int(np.argmax(ious))
                if ious[j] >= self.START_IOU:
                    chosen, status = j, "started"
            if chosen is None:
                j = self._search(boxes, app)
                if j is not None:
                    chosen, status = j, ("started" if self.tid is None else "reacquired")

        if chosen is not None:
            self._accept(idx, boxes[chosen], int(tids[chosen]), status, app(chosen), tids)
        else:
            self._miss(idx)
        return chosen

    # ---- internals -----------------------------------------------------------
    def _plausible(self, box, app_vec):
        """Is the box with our locked ID still the same person (not an ID swap)?"""
        limit = self.JUMP_HEIGHTS * max(self.last_h, 1.0) * (1 + self.lost)
        if np.linalg.norm(feet_of(box) - self.last_feet) > limit:
            return False
        ad = appearance_distance(self.template, app_vec)
        return ad is None or ad <= self.APP_SWAP

    def _search(self, boxes, app):
        h = max(self.last_h, 1.0)
        trusted = self.lost <= self.POSITION_TRUST_S * self.fps
        t = self.lost / self.fps
        radius = min(self.RADIUS_BASE + self.RADIUS_ACCEL * t * t, self.RADIUS_MAX) * h
        expected = self.last_feet + self.vel * min(self.lost, self.PREDICT_MAX_FRAMES)   # where they should be now
        scored = []
        for j, b in enumerate(boxes):
            ad = appearance_distance(self.template, app(j))
            if trusted:
                d = float(np.linalg.norm(feet_of(b) - expected))
                if d > radius or (ad is not None and ad > self.APP_MAX):
                    continue
                score = d / radius + (ad / self.APP_MAX if ad is not None else 0.5)
            else:
                if ad is None or ad > self.APP_STRICT:
                    continue
                score = ad / self.APP_STRICT
            scored.append((score, j))
        if not scored:
            return None
        scored.sort()
        self._ambiguous = len(scored) > 1 and scored[1][0] < scored[0][0] * 1.25
        return scored[0][1]

    def _accept(self, idx, box, tid, status, app_vec, all_tids):
        self.tid, self.status, self.current_box = tid, status, box.copy()
        self.tracked += 1
        if status == "reacquired":
            # doubtful if several candidates fit, or if we landed on someone who was already
            # on screen next to the target (a teammate, not the target under a new ID)
            self.uncertain = bool(self._ambiguous or tid in self.prev_tids)
            self.reacquired += 1
            self.ambiguous += int(self.uncertain)
        elif status == "tracked":
            self.uncertain = False
        feet = feet_of(box)
        if self.prev_idx == idx - 1:                                     # update the motion estimate
            v = 0.7 * self.vel + 0.3 * (feet - self.last_feet)
            cap = self.MAX_SPEED_H * max(self.last_h, 1.0)
            n = float(np.linalg.norm(v))
            self.vel = v if n <= cap else v * (cap / n)
        elif status != "tracked":
            self.vel = np.zeros(2)                                       # unknown after a gap
        self.last_box, self.last_feet, self.last_h, self.lost = box.copy(), feet, float(box[3] - box[1]), 0
        if app_vec is not None and status in ("tracked", "started"):
            self.template = (app_vec.copy() if self.template is None else
                             (1 - self.TEMPLATE_ALPHA) * self.template + self.TEMPLATE_ALPHA * app_vec)

        pos = feet / self.px_per_m                                       # metrics, in meters
        if self.prev_idx == idx - 1 and self.pos_hist:
            step = float(np.linalg.norm(pos - self.pos_hist[-1]))
            if step * self.fps * 3.6 <= self.max_kmh:                    # ignore jumps
                self.distance += step
        else:
            self.pos_hist.clear()
        self.pos_hist.append(pos)
        if len(self.pos_hist) >= 2:
            kmh = (float(np.linalg.norm(self.pos_hist[-1] - self.pos_hist[0]))
                   / ((len(self.pos_hist) - 1) / self.fps) * 3.6)
            if kmh <= self.max_kmh:
                self.speed = kmh
                self.top_speed = max(self.top_speed, kmh)
                self.speeds.append(kmh)
        self.prev_idx = idx
        self.prev_tids = {int(t) for t in all_tids if int(t) != tid}
        self.trail.append((int(feet[0]), int(feet[1])))
        known = len(self.pos_hist) >= 2                                  # speed needs two consecutive frames
        self.records.append((idx, idx / self.fps, status, tid, f"{feet[0]:.1f}", f"{feet[1]:.1f}",
                             f"{self.speed:.2f}" if known else "", f"{self.distance:.2f}"))

    def _miss(self, idx):
        self.lost += 1
        self.status = "lost" if self.tid is not None else "waiting"
        self.current_box, self.speed = None, 0.0
        self.pos_hist.clear()
        if not self.trail or self.trail[-1] is not None:
            self.trail.append(None)                                      # break the trail line
        self.records.append((idx, idx / self.fps, self.status, "", "", "", "",
                             f"{self.distance:.2f}"))

    # ---- drawing -------------------------------------------------------------
    def draw(self, frame, idx=None):
        """Highlight the target (or show that it is lost) and draw its recent path."""
        if idx is not None and idx < self.start_idx:
            return frame
        pts = list(self.trail)
        n = len(pts)
        for k in range(1, n):
            if pts[k] is None or pts[k - 1] is None:
                continue
            t = k / n
            cv2.line(frame, pts[k - 1], pts[k], tuple(int(c * (0.35 + 0.65 * t)) for c in TARGET_BGR),
                     1 + int(2 * t), cv2.LINE_AA)

        if self.current_box is not None:
            x1, y1, x2, y2 = (int(v) for v in self.current_box)
            cx, w = (x1 + x2) // 2, x2 - x1
            axes = (max(int(w * 0.65), 10), max(int(w * 0.22), 5))
            overlay = frame.copy()
            cv2.ellipse(overlay, (cx, y2), axes, 0, 0, 360, TARGET_BGR, -1, cv2.LINE_AA)
            frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)
            cv2.ellipse(frame, (cx, y2), axes, 0, 0, 360, (20, 20, 20), 6, cv2.LINE_AA)
            cv2.ellipse(frame, (cx, y2), axes, 0, 0, 360, TARGET_BGR, 3, cv2.LINE_AA)
            tri = np.array([[cx, y1 - 4], [cx - 9, y1 - 22], [cx + 9, y1 - 22]], np.int32)
            cv2.fillPoly(frame, [tri], TARGET_BGR)
            cv2.polylines(frame, [tri], True, (20, 20, 20), 1, cv2.LINE_AA)
            speed_txt = f"{self.speed:.1f} km/h" if len(self.pos_hist) >= 2 else "-- km/h"
            text = f"TARGET  {speed_txt}  {self.distance:.0f} m"
            if self.status == "reacquired":
                text += "  (re-acquired?)" if self.uncertain else "  (re-acquired)"
            (tw, th), _ = cv2.getTextSize(text, FONT, 0.5, 1)
            ty = max(y1 - 28, th + 8)
            tx = int(np.clip(cx - tw // 2, 2, max(frame.shape[1] - tw - 8, 2)))
            cv2.rectangle(frame, (tx - 4, ty - th - 5), (tx + tw + 4, ty + 5), (20, 20, 20), -1)
            cv2.putText(frame, text, (tx, ty), FONT, 0.5, TARGET_BGR, 1, cv2.LINE_AA)
        else:
            if self.tid is None:
                msg = "TARGET: locking on..."
            else:
                msg = f"TARGET LOST - searching ({self.lost} frames)"
                cv2.circle(frame, (int(self.last_feet[0]), int(self.last_feet[1])),
                           max(int(self.last_h * 0.3), 12), TARGET_BGR, 2, cv2.LINE_AA)
                cv2.putText(frame, "?", (int(self.last_feet[0]) - 6, int(self.last_feet[1]) + 6),
                            FONT, 0.7, TARGET_BGR, 2, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(msg, FONT, 0.6, 2)
            y0 = frame.shape[0] - 16
            cv2.rectangle(frame, (8, y0 - th - 8), (tw + 24, y0 + 8), (20, 20, 20), -1)
            cv2.putText(frame, msg, (16, y0), FONT, 0.6, TARGET_BGR, 2, cv2.LINE_AA)
        return frame

    # ---- results -------------------------------------------------------------
    def save_csv(self, path):
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "time_s", "status", "track_id", "feet_x_px", "feet_y_px",
                        "speed_kmh", "distance_m"])
            w.writerows(self.records)

    def summary_text(self):
        if not self.frames:
            return "Target: the video ended before the target's start frame."
        pct = 100.0 * self.tracked / self.frames
        avg = float(np.mean(self.speeds)) if self.speeds else 0.0
        return (f"Target summary: followed in {self.tracked} of {self.frames} frames ({pct:.0f}%), "
                f"re-acquired {self.reacquired}x ({self.ambiguous} uncertain), "
                f"distance {self.distance:.0f} m, average {avg:.1f} km/h, top {self.top_speed:.1f} km/h")
