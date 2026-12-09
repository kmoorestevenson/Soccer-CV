"""
Decide what kind of stoppage a referee whistle marks, from what can be seen around it.

This is a rule-based GUESS, not a model trained on real matches. It only uses cues the
pipeline already has (player boxes, teams, the ball), and every answer comes with the
evidence behind it so you can judge it. Each whistle also gets a blank `manual_category`
column in the CSV for corrections.

Categories
  Period end                              3+ whistles in quick succession (a triple blast)
  Foul or injury (player down)            a player lying on the ground around the whistle
  Foul (contact)                          opposing players overlapping just before the whistle
  Ball out of play (likely)               ball seen heading out of the frame and gone (fixed camera), or not
                                          visible before the whistle and last seen near the frame edge
  No-contact stoppage (offside or other)  none of the above; offside needs pitch lines, which are not known here
  Unknown                                 no video around the whistle
"""
import numpy as np

PRE_S = 2.0               # look this far before a whistle ...
POST_S = 1.5              # ... and this far after it
CHAIN_GAP_S = 1.5         # whistles starting closer than this belong to one burst (triple blasts start ~1 s apart)
BURST_MIN = 3             # a burst of this many whistles = end of a period
FALLEN_RATIO = 1.1        # a person box this much wider than tall = player on the ground
FALLEN_MIN_S = 0.3        # ... for at least this long
CONTACT_MIN_S = 0.2       # opposing players must overlap for at least this long
BALL_MISSING_FRAC = 0.6   # ball unseen in this share of the second before the whistle = "ball lost"
EDGE_FRAC = 0.10          # last ball position within this share of the frame edge = "at the edge"
BALL_RELIABLE_FRAC = 0.25 # the ball must be detected in at least this share of the video so far ...
RELIABLE_MIN_S = 10.0     # ... judged once this many seconds have been seen (before that, assume it is fine)
NEAR_SIZES = 3.0          # "near the ball" = within this many body sizes
EXIT_WINDOW_S = 4.0       # a ball that left the frame this long before the whistle (or just after) counts


# ------------------------------------------------------------ per-frame cues
def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _near_ball(box, ball_xy):
    """True when the ball is not visible (cannot check) or the box is within NEAR_SIZES of it."""
    if ball_xy is None:
        return True
    size = max(box[3] - box[1], box[2] - box[0], 1.0)
    return float(np.hypot((box[0] + box[2]) / 2 - ball_xy[0], (box[1] + box[3]) / 2 - ball_xy[1])) <= NEAR_SIZES * size


def is_fallen(box):
    return (box[2] - box[0]) / max(box[3] - box[1], 1.0) >= FALLEN_RATIO


def count_fallen(boxes, ball_xy):
    """Players lying on the ground (box wider than tall), near the ball when it is visible."""
    return sum(1 for b in boxes if is_fallen(b) and _near_ball(b, ball_xy))


def count_contacts(team_boxes, ball_xy, iou_min=0.05):
    """Pairs of opposing-team players whose boxes overlap, near the ball when it is visible.
    team_boxes: list of (team_name, box)."""
    n = 0
    for i in range(len(team_boxes)):
        for j in range(i + 1, len(team_boxes)):
            (ta, a), (tb, b) = team_boxes[i], team_boxes[j]
            if ta != tb and _iou(a, b) >= iou_min and _near_ball(a, ball_xy):
                n += 1
    return n


# ------------------------------------------------------------- classification
def burst_of(i, events):
    """(first, last) index of the whistles that form one quick burst with whistle i."""
    starts = [e["start"] for e in events]
    lo = hi = i
    while lo > 0 and starts[lo] - starts[lo - 1] <= CHAIN_GAP_S:
        lo -= 1
    while hi < len(starts) - 1 and starts[hi + 1] - starts[hi] <= CHAIN_GAP_S:
        hi += 1
    return lo, hi


def _result(category, confidence, evidence):
    return {"category": category, "confidence": confidence, "evidence": evidence}


def classify_stoppage(i, events, ctx, fps, frame_size):
    """Classify whistle i.
    events:     whistles sorted by time (dicts with start/end in seconds)
    ctx:        per-frame dicts {"t", "ball": (x, y) or None, "fallen": int, "contacts": int}
    frame_size: (width, height) in pixels
    Returns {"category", "confidence" (low/medium/high), "evidence"}."""
    t0, (W, H), dt = events[i]["start"], frame_size, 1.0 / fps

    lo, hi = burst_of(i, events)
    if hi - lo + 1 >= BURST_MIN:
        span = events[hi]["start"] - events[lo]["start"]
        return _result("Period end", "medium",
                       f"{hi - lo + 1} whistles within {span:.1f}s (a triple blast usually ends a half or the match)")

    def sel(a, b):
        return [c for c in ctx if a <= c["t"] <= b]

    window = sel(t0 - PRE_S, t0 + POST_S)
    if not window:
        return _result("Unknown", "low", "no video frames around this whistle")

    fallen_s = dt * sum(1 for c in sel(t0 - 0.5, t0 + POST_S) if c["fallen"] > 0)
    contact_s = dt * sum(1 for c in sel(t0 - 1.0, t0 + 0.5) if c["contacts"] > 0)
    pre = sel(t0 - 1.0, t0)
    missing = 1.0 - (sum(1 for c in pre if c["ball"] is not None) / len(pre)) if pre else 1.0
    last = next((c["ball"] for c in reversed(sel(t0 - 3.0, t0)) if c["ball"] is not None), None)
    at_edge = last is not None and (last[0] < EDGE_FRAC * W or last[0] > (1 - EDGE_FRAC) * W
                                    or last[1] < EDGE_FRAC * H or last[1] > (1 - EDGE_FRAC) * H)

    if fallen_s >= FALLEN_MIN_S:
        ev = f"player on the ground for {fallen_s:.1f}s around the whistle"
        if contact_s >= CONTACT_MIN_S:
            return _result("Foul or injury (player down)", "medium", ev + f"; opposing players in contact {contact_s:.1f}s")
        return _result("Foul or injury (player down)", "low", ev)
    if contact_s >= CONTACT_MIN_S:
        return _result("Foul (contact)", "low", f"opposing players overlapping for {contact_s:.1f}s before the whistle")
    # "ball missing" only means something if the ball is normally found; if the detector rarely
    # sees it in this video, a missing ball says nothing about play having stopped
    seen_share = sum(1 for c in ctx if c["ball"] is not None) / len(ctx)
    ball_reliable = len(ctx) < RELIABLE_MIN_S * fps or seen_share >= BALL_RELIABLE_FRAC

    # the ball was seen heading out of the frame and then did not come back (fixed camera assumed)
    exits = [c for c in sel(t0 - EXIT_WINDOW_S, t0 + 0.5) if c.get("ball_exit")]
    if exits and ball_reliable:
        side = exits[-1]["ball_exit"]
        seen = [c["t"] for c in sel(t0 - EXIT_WINDOW_S - 2.0, t0) if c["ball"] is not None]
        ago = f"; last seen {t0 - seen[-1]:.1f}s before the whistle" if seen else ""
        still_gone = not any(c["ball"] is not None for c in sel(t0 - 0.3, t0))
        return _result("Ball out of play (likely)", "high" if still_gone else "medium",
                       f"ball was moving toward the {side} edge of the frame and then disappeared{ago}")

    if missing >= BALL_MISSING_FRAC and ball_reliable:
        where = "last seen near the frame edge" if at_edge else (
            "never seen nearby" if last is None else "last seen away from the edge")
        conf = "medium" if at_edge else "low"
        return _result("Ball out of play (likely)", conf, f"ball not visible in {missing:.0%} of the second before the whistle; {where}")
    if not ball_reliable:
        return _result("No-contact stoppage (offside or other)", "low",
                       f"no player down, no contact seen; the ball is detected in only {seen_share:.0%} of this video, "
                       "so 'ball out of play' cannot be judged")
    return _result("No-contact stoppage (offside or other)", "low",
                   "ball in view, no player down, no contact; offside cannot be confirmed without pitch lines")
