"""
Color helpers: sampling an object's color, naming it, and the startup prompt where you
assign jersey colors.
"""
import sys

import cv2
import numpy as np

import config as cfg


def lab_of(bgr):
    return cv2.cvtColor(np.uint8([[np.clip(bgr, 0, 255)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


def dominant_bgr(frame, box, torso=True):
    """Median color of the object, ignoring green pitch pixels.
    For people, only the torso (jersey) is sampled."""
    x1, y1, x2, y2 = map(int, box)
    h, w = y2 - y1, x2 - x1
    if h < 4 or w < 4:
        return None
    if torso:
        y1, y2 = y1 + int(0.15 * h), y1 + int(0.55 * h)
        x1, x2 = x1 + int(0.2 * w), x2 - int(0.2 * w)
    crop = frame[max(y1, 0):y2, max(x1, 0):x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] > 35) & (hsv[:, 0] < 85) & (hsv[:, 1] > 60)
    pixels = crop.reshape(-1, 3)[~grass]
    if len(pixels) < 10:
        pixels = crop.reshape(-1, 3)
    return np.median(pixels, axis=0)


def smooth(prev, new):
    """Exponential moving average of a color (so it does not flicker from frame to frame)."""
    if new is None:
        return prev
    return new if prev is None else cfg.COLOR_EMA * new + (1 - cfg.COLOR_EMA) * prev


def color_name(bgr):
    h, s, v = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0]
    if v < 60:
        return "black"
    if s < 40:
        return "white" if v > 180 else "gray"
    if h < 8 or h >= 170:
        return "red"
    if h < 20:
        return "orange"
    if h < 35:
        return "yellow"
    if h < 85:
        return "green"
    if h < 100:
        return "cyan"
    if h < 130:
        return "blue"
    if h < 160:
        return "purple"
    return "pink"


# ---------------------------------------------------- user-assigned jersey colors
def parse_color(text):
    """Color name, #RRGGBB hex, or 'R,G,B' -> BGR array (None if unreadable)."""
    t = text.strip().lower()
    if t in cfg.NAMED_COLORS:
        return np.array(cfg.NAMED_COLORS[t], dtype=float)
    try:
        if t.startswith("#") and len(t) == 7:
            r, g, b = (int(t[i:i + 2], 16) for i in (1, 3, 5))
        else:
            r, g, b = (int(p) for p in t.replace(",", " ").split())
    except ValueError:
        return None
    return np.clip(np.array([b, g, r], dtype=float), 0, 255)


def prompt_for_jersey_colors():
    """Ask which jersey colors the referee and each team wear (Enter skips any).
    Returns {"REF": lab, "Team A": lab, "Team B": lab} for the ones given.
    Skipped entirely (returns {}) when the script is not run from a terminal."""
    out = {}
    if not sys.stdin.isatty():
        return out
    print("\nAssign jersey colors to help tell players and referee apart.")
    print("Enter a color name, a hex code (#RRGGBB) or R,G,B. Press Enter to skip.")
    try:
        for key, question in (("REF", "Referee jersey color"),
                              ("Team A", "Team A jersey color"),
                              ("Team B", "Team B jersey color")):
            while True:
                raw = input(f"  {question}: ")
                if not raw.strip():
                    break
                bgr = parse_color(raw)
                if bgr is not None:
                    out[key] = lab_of(bgr)
                    break
                print(f"    Couldn't read '{raw}'. Names: {', '.join(sorted(cfg.NAMED_COLORS))}")
    except EOFError:
        pass
    print()
    return out


def match_user_color(user_colors, bgr):
    """Nearest user-assigned jersey color ("REF" / "Team A" / "Team B"),
    or None if nothing is assigned or nothing is close enough."""
    if not user_colors:
        return None
    lab = lab_of(bgr)
    key = min(user_colors, key=lambda k: np.linalg.norm(user_colors[k] - lab))
    return key if np.linalg.norm(user_colors[key] - lab) <= cfg.COLOR_MATCH_MAX else None
