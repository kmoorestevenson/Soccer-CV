"""Click where an incident happened. The window stops just before every whistle and stoppage.

The place of a call is not always the ball: the foul can be off the ball, or the ball can have rolled on before the whistle.
Marks go to a small CSV as soon as they are made, so you can quit at any time and carry on later.
"""
from __future__ import annotations

import csv
import os

import cv2

WINDOW = "mark incidents"
FIELDS = ["event", "event_s", "time_s", "x", "y", "no_call"]
SAME_S = 0.3        # an event and a saved mark this close in time are the same one
HELP = "click = mark the place   a / d = 1 frame   j / l = half a second   space = play   " \
       "enter = next   b = back   x = no call here   q = quit"


# ------------------------------------------------------------------ marks file
def load_marks(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return [{"event": r["event"], "event_s": float(r["event_s"]), "no_call": r["no_call"] == "1",
                 "time_s": float(r["time_s"]) if r["time_s"] else None,
                 "spot": (float(r["x"]), float(r["y"])) if r["x"] else None} for r in csv.DictReader(fh)]


def save_marks(path, marks):
    with open(path + ".tmp", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        for m in sorted(marks, key=lambda m: m["event_s"]):
            x, y = m["spot"] or ("", "")
            w.writerow([m["event"], m["event_s"], "" if m["time_s"] is None else m["time_s"], x, y, int(m["no_call"])])
    os.replace(path + ".tmp", path)


def mark_of(marks, event_s):
    return next((m for m in marks if abs(m["event_s"] - event_s) <= SAME_S), None)


# ------------------------------------------------------------------ what the keys and clicks do
class Marker:
    """State of the window, without the window: keys and clicks in, frame number and marks out."""

    def __init__(self, events, marks, n_frames, fps, on_ground=lambda frame, x, y: True, save=lambda marks: None):
        self.events, self.marks, self.n, self.fps = events, marks, n_frames, fps
        self.on_ground, self.save = on_ground, save
        self.playing, self.done, self.note = False, False, ""
        todo = [i for i, e in enumerate(events) if mark_of(marks, e["event_s"]) is None]
        self.go(todo[0] if todo else 0)

    @property
    def event(self):
        return self.events[self.i]

    @property
    def mark(self):
        return mark_of(self.marks, self.event["event_s"])

    def go(self, i):
        self.i, self.playing, self.note = i, False, ""
        m = self.mark
        self.seek(round((m["time_s"] if m and m["spot"] else self.event["look_s"]) * self.fps))

    def seek(self, frame):
        self.frame = min(max(int(frame), 0), self.n - 1)

    def tick(self):
        if self.playing:
            self.seek(self.frame + 1)
            self.playing = self.frame < self.n - 1

    def _put(self, time_s, spot, no_call):
        old = self.mark
        if old:
            self.marks.remove(old)
        self.marks.append({"event": self.event["event"], "event_s": self.event["event_s"], "time_s": time_s, "spot": spot,
                           "no_call": no_call})
        self.save(self.marks)

    def click(self, x, y):
        self.playing = False
        if not self.on_ground(self.frame, x, y):
            self.note = "click on the ground, at the players' feet"
            return
        self.note = ""
        self._put(round(self.frame / self.fps, 3), (x, y), False)

    def key(self, ch):
        step = {"a": -1, "d": 1, "j": -round(self.fps / 2), "l": round(self.fps / 2)}.get(ch)
        if step:
            self.playing = False
            self.seek(self.frame + step)
        elif ch == " ":
            self.playing = not self.playing
        elif ch == "b":
            self.go(max(self.i - 1, 0))
        elif ch in ("\r", "\n", "x"):
            if ch == "x":
                self._put(None, None, True)
            if self.i + 1 < len(self.events):
                self.go(self.i + 1)
            else:
                self.done = True
        elif ch in ("q", "\x1b"):
            self.done = True


# ------------------------------------------------------------------ the window
def _line(img, s, y, scale, col=(255, 255, 255)):
    (w, h), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (8, y - h - 6), (16 + w, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def draw(img, mk):
    img, u, e, m = img.copy(), img.shape[1] / 1920, mk.event, mk.mark
    _line(img, f"{mk.i + 1} of {len(mk.events)}: {e['event']} at {e['event_s']:.2f} s     now {mk.frame / mk.fps:.2f} s",
          int(40 * u) + 4, 0.9 * u)
    state = ("no call here" if m["no_call"] else f"marked at {m['time_s']:.2f} s") if m else "go to the incident and click where it happened"
    _line(img, mk.note or state, int(84 * u) + 4, 0.8 * u, (80, 200, 255) if mk.note or not m else (120, 230, 120))
    _line(img, HELP, img.shape[0] - int(18 * u), 0.7 * u)
    if m and m["spot"] and round(m["time_s"] * mk.fps) == mk.frame:
        c = tuple(int(v) for v in m["spot"])
        cv2.circle(img, c, int(18 * u) + 2, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.circle(img, c, int(18 * u) + 2, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(img, c, (255, 255, 255), cv2.MARKER_CROSS, int(14 * u) + 2, 2, cv2.LINE_AA)
    return img


def run_window(video, mk):
    """Show the video and hand keys and clicks to mk until it is done. Needs a screen."""
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    except cv2.error:
        raise SystemExit("Could not open a window. Marking needs a screen and opencv-python (not opencv-python-headless).")
    cap, at, img = cv2.VideoCapture(video), -1, None
    cv2.resizeWindow(WINDOW, 1280, round(1280 * cap.get(cv2.CAP_PROP_FRAME_HEIGHT) / cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    cv2.setMouseCallback(WINDOW, lambda what, x, y, *_: mk.click(x, y) if what == cv2.EVENT_LBUTTONDOWN else None)
    while not mk.done:
        if at != mk.frame:
            if mk.frame != at + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, mk.frame)
            ok, got = cap.read()
            img, at = got if ok else img, mk.frame
            if img is None:
                raise SystemExit(f"cannot read {video}")
        cv2.imshow(WINDOW, draw(img, mk))
        k = cv2.waitKey(max(int(1000 / mk.fps), 1) if mk.playing else 30)
        if k >= 0:
            mk.key(chr(k & 0xFF))
        elif cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break  # closed with the mouse
        mk.tick()
    cap.release()
    cv2.destroyAllWindows()
