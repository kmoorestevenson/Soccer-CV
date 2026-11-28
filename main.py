"""
Minimal soccer detection + metrics, with each object drawn in its own detected color
and referees labeled.

Per object: role (player / REF), dominant color, color name, speed (km/h),
distance (m), confidence.

Usage: python minimal_metrics.py match.mp4 match_annotated.mp4
Requires: pip install ultralytics supervision opencv-python numpy
"""
import sys
from collections import Counter, defaultdict, deque

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

SOURCE = sys.argv[1] if len(sys.argv) > 1 else "video-clip-1.mp4"
TARGET = sys.argv[2] if len(sys.argv) > 2 else "video-clip-3-annotated.mp4"

PERSON_IDS = [1, 2, 3]        # your model's class ids for people (players, referee, ...)
BALL_IDS = [0]                # your model's class id for the ball
PIXELS_PER_METER = 10.0       # ROUGH: only meaningful for a fixed camera; calibrate for real units
WINDOW = 5                    # frames used to estimate speed
COLOR_EMA = 0.2               # how fast an object's color estimate adapts (0-1)
ROLE_VOTES = 30               # frames of history for the referee/player vote
BALL_RADIUS_PX = 150          # "near the ball" radius, in pixels (tune for your footage)
INCLUDE_REFEREE_NEAR = False  # count the referee in the nearby-players total?
HIGHLIGHT_BGR = (255, 0, 255) # color used to highlight players inside the radius (BGR)
REF_HIGHLIGHT_BGR = (0, 255, 255)    # constant referee highlight + referee-ball line (yellow, BGR)
BALL_HIGHLIGHT_BGR = (255, 255, 0)   # constant ball highlight (cyan, BGR)

# detection thresholds (the model runs at the lower of the two, then each class is filtered)
PERSON_CONF = 0.25            # min confidence for people
BALL_CONF = 0.08              # min confidence for ball candidates (low: the ball scores low)
# ball candidate selection
MAX_JUMP_PX = 200             # max plausible ball movement per frame (grows while the ball is missing)
BALL_TRUST_CONF = 0.40        # a candidate at least this confident is accepted even after a big jump
BALL_FORGET_FRAMES = 30       # forget the last ball position after this many frames without a ball

# fallback searches, tried in this order when the normal full-frame pass finds no ball
ENABLE_ROI_SEARCH = True      # option 4: re-run the model on an upscaled crop around the last ball position
ROI_SIZE = 384                # crop width/height in px (grows while the ball stays missing)
ROI_IMGSZ = 640               # size the crop is upscaled to for inference
ENABLE_SLICED_SEARCH = True   # option 3: run the model on overlapping tiles (slower, finds tiny balls)
SLICE_SIZE = 640              # tile width/height in px
SLICE_OVERLAP = 0.25          # fraction of overlap between neighboring tiles
SLICE_IMGSZ = 640             # inference size per tile (raise, e.g. 960, to magnify the ball more)
SLICE_EVERY_N = 3             # only run the sliced search on every Nth frame (it is expensive)

# lines connecting teammates (players with the same jersey)
TEAM_LINES = True             # turn the teammate lines on/off
TEAM_LINK_K = 2               # connect each player to their K nearest teammates (None = connect every pair)
TEAM_LINE_THICKNESS = 2       # line width in px (a thin dark outline is drawn underneath for contrast)

model = YOLO("weights.pt")
fps = sv.VideoInfo.from_video_path(SOURCE).fps or 25.0
tracker = sv.ByteTrack()

# per-track state
history = defaultdict(lambda: deque(maxlen=WINDOW + 1))
distance = defaultdict(float)
color_state = {}                      # tracker_id -> smoothed BGR color
role_votes = defaultdict(lambda: deque(maxlen=ROLE_VOTES))   # tracker_id -> [is_referee, ...]
ball_history = deque(maxlen=WINDOW + 1)
ball_color = None
last_ball_xy = None                   # last accepted ball center (px)
ball_missing = 0                      # consecutive frames without an accepted ball


# ------------------------------------------------------------------ helpers
def speed_kmh(points):
    if len(points) < 2:
        return 0.0
    d = np.linalg.norm(points[-1] - points[0])
    return d / ((len(points) - 1) / fps) * 3.6


def center_bottom(box):  # player's feet
    return np.array([(box[0] + box[2]) / 2, box[3]]) / PIXELS_PER_METER


def center(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]) / PIXELS_PER_METER


def players_near_ball(people, ball, radius_px):
    """Return {index_in_people: distance_px} for every person whose feet are within
    radius_px of the ball center. Empty if there is no ball or no people."""
    if len(people) == 0 or len(ball) == 0:
        return {}
    ball_xy = np.array([(ball.xyxy[0, 0] + ball.xyxy[0, 2]) / 2,
                        (ball.xyxy[0, 1] + ball.xyxy[0, 3]) / 2])
    feet = np.column_stack([(people.xyxy[:, 0] + people.xyxy[:, 2]) / 2, people.xyxy[:, 3]])
    dist = np.linalg.norm(feet - ball_xy, axis=1)
    return {int(i): float(dist[i]) for i in np.flatnonzero(dist <= radius_px)}


def feet_of(box):
    return (int((box[0] + box[2]) / 2), int(box[3]))


def highlight_player(frame, box, ball_xy=None, color=HIGHLIGHT_BGR):
    """Translucent filled ellipse at the feet; optional thin line to the ball."""
    x1, _, x2, y2 = (int(v) for v in box)
    w = x2 - x1
    feet = feet_of(box)
    overlay = frame.copy()
    cv2.ellipse(overlay, feet, (max(int(w * 0.6), 8), max(int(w * 0.2), 4)),
                0, 0, 360, color, -1, cv2.LINE_AA)
    frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
    if ball_xy is not None:
        cv2.line(frame, feet, ball_xy, color, 1, cv2.LINE_AA)
    return frame


def highlight_ball(frame, ball_box, color=BALL_HIGHLIGHT_BGR):
    """Translucent filled circle with a solid outline around the ball."""
    cx, cy = int((ball_box[0] + ball_box[2]) / 2), int((ball_box[1] + ball_box[3]) / 2)
    r = max(int(max(ball_box[2] - ball_box[0], ball_box[3] - ball_box[1])), 12)
    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), r, color, -1, cv2.LINE_AA)
    frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)
    cv2.circle(frame, (cx, cy), r, color, 3, cv2.LINE_AA)
    return frame


def connect(frame, p1, p2, color, thickness=2):
    """Line between two points with the pixel distance written at its midpoint."""
    cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)
    dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
    text = f"{dist:.0f}px"
    cv2.putText(frame, text, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return frame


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
    if new is None:
        return prev
    return new if prev is None else COLOR_EMA * new + (1 - COLOR_EMA) * prev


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


def as_sv_color(bgr):
    b, g, r = (int(c) for c in bgr)
    return sv.Color(r=r, g=g, b=b)


def text_color_for(bgr):
    luminance = 0.114 * bgr[0] + 0.587 * bgr[1] + 0.299 * bgr[2]
    return sv.Color.BLACK if luminance > 140 else sv.Color.WHITE


def draw_label(frame, det, text, bgr, position):
    annotator = sv.LabelAnnotator(
        color=as_sv_color(bgr), text_color=text_color_for(bgr),
        text_scale=0.45, text_position=position,
    )
    return annotator.annotate(frame, det, [text])


# ------------------------------------------------------- referee identification
def lab_of(bgr):
    return cv2.cvtColor(np.uint8([[np.clip(bgr, 0, 255)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


def fit_referee_clusters(path, max_samples=40, stride=30):
    """Pass 1: cluster jersey colors into 3 groups (team A, team B, referee).
    The smallest cluster is the referee: ~1-3 of them vs ~20 players per frame."""
    samples = []
    for i, frame in enumerate(sv.get_video_frames_generator(path, stride=stride)):
        if i >= max_samples:
            break
        det = sv.Detections.from_ultralytics(model(frame, imgsz=1280, conf=0.25, verbose=False)[0])
        for box in det.xyxy[np.isin(det.class_id, PERSON_IDS)]:
            c = dominant_bgr(frame, box)
            if c is not None:
                samples.append(lab_of(c))
    if len(samples) < 3:
        return None, None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, labels, centers = cv2.kmeans(np.array(samples, np.float32), 3, None, criteria, 5,
                                    cv2.KMEANS_PP_CENTERS)
    return centers, int(np.argmin(np.bincount(labels.ravel(), minlength=3)))


def looks_like_referee(bgr):
    if centers is None:
        return False
    d = np.linalg.norm(centers - lab_of(bgr), axis=1)
    return int(np.argmin(d)) == referee_cluster


# ------------------------------------------------------- user-assigned jersey colors
COLOR_MATCH_MAX = 70   # max Lab distance for a jersey to count as matching an assigned color

NAMED_COLORS = {  # BGR
    "red": (40, 40, 220), "maroon": (0, 0, 128), "orange": (0, 140, 255),
    "yellow": (0, 230, 255), "green": (60, 180, 60), "cyan": (255, 220, 0),
    "sky": (235, 206, 135), "blue": (220, 90, 20), "navy": (128, 0, 0),
    "purple": (180, 50, 130), "pink": (200, 120, 255), "brown": (40, 70, 120),
    "white": (245, 245, 245), "gray": (128, 128, 128), "grey": (128, 128, 128),
    "black": (25, 25, 25),
}


def parse_color(text):
    """Color name, #RRGGBB hex, or 'R,G,B' -> BGR array (None if unreadable)."""
    t = text.strip().lower()
    if t in NAMED_COLORS:
        return np.array(NAMED_COLORS[t], dtype=float)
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
    Returns {"REF": lab, "Team A": lab, "Team B": lab} for the ones given."""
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
                print(f"    Couldn't read '{raw}'. Names: {', '.join(sorted(NAMED_COLORS))}")
    except EOFError:
        pass
    print()
    return out


def match_user_color(bgr):
    """Nearest user-assigned jersey color ("REF" / "Team A" / "Team B"),
    or None if nothing is assigned or nothing is close enough."""
    if not user_colors:
        return None
    lab = lab_of(bgr)
    key = min(user_colors, key=lambda k: np.linalg.norm(user_colors[k] - lab))
    return key if np.linalg.norm(user_colors[key] - lab) <= COLOR_MATCH_MAX else None


# Referee detection uses, in this order of availability: your assigned referee color
# and/or the model's "referee" class (either one counts); otherwise automatic
# jersey-color clustering.
REF_CLASS_IDS = [i for i, n in model.names.items() if "referee" in str(n).lower()]
print("Model classes:", model.names)
user_colors = prompt_for_jersey_colors()
if "REF" in user_colors or REF_CLASS_IDS:
    centers, referee_cluster = None, None
    if "REF" in user_colors:
        print("Using your assigned referee jersey color.")
    if REF_CLASS_IDS:
        print("Using the model's referee class:", REF_CLASS_IDS)
else:
    print("Pass 1: learning jersey colors...")
    centers, referee_cluster = fit_referee_clusters(SOURCE)
# ------------------------------------------------------------ teams (for teammate lines)
GK_CLASS_IDS = [i for i, n in model.names.items() if "keeper" in str(n).lower()]


def lab_to_bgr(lab):
    return cv2.cvtColor(np.uint8([[np.clip(lab, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0].astype(float)


def fit_team_centers(path, max_samples=40, stride=30):
    """Learn two team colors automatically: cluster the jersey colors of people who are
    not referees or goalkeepers into 2 groups. Returns {"Team A": lab, "Team B": lab} or {}."""
    samples = []
    for i, frame in enumerate(sv.get_video_frames_generator(path, stride=stride)):
        if i >= max_samples:
            break
        det = sv.Detections.from_ultralytics(
            model(frame, imgsz=1280, conf=PERSON_CONF, verbose=False)[0])
        for box, cid in zip(det.xyxy, det.class_id):
            cid = int(cid)
            if cid not in PERSON_IDS or cid in REF_CLASS_IDS or cid in GK_CLASS_IDS:
                continue
            c = dominant_bgr(frame, box)
            if c is None:
                continue
            lab = lab_of(c)
            if "REF" in user_colors and match_user_color(c) == "REF":
                continue
            if centers is not None and int(np.argmin(np.linalg.norm(centers - lab, axis=1))) == referee_cluster:
                continue
            samples.append(lab)
    if len(samples) < 4:
        return {}
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, _, cen = cv2.kmeans(np.array(samples, np.float32), 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    return {"Team A": cen[0], "Team B": cen[1]}


def draw_team_links(frame, pts, color):
    """Connect teammates: each player to their TEAM_LINK_K nearest teammates (or all pairs)."""
    if len(pts) < 2:
        return
    p = np.array(pts, dtype=float)
    dist = np.linalg.norm(p[:, None] - p[None], axis=2)
    if TEAM_LINK_K is None:
        pairs = {(i, j) for i in range(len(p)) for j in range(i + 1, len(p))}
    else:
        pairs = set()
        for i in range(len(p)):
            for j in np.argsort(dist[i])[1:TEAM_LINK_K + 1]:
                pairs.add((min(i, int(j)), max(i, int(j))))
    col = tuple(int(c) for c in color)
    for i, j in pairs:   # dark underlay first so the line shows on any background
        cv2.line(frame, pts[i], pts[j], (20, 20, 20), TEAM_LINE_THICKNESS + 2, cv2.LINE_AA)
    for i, j in pairs:
        cv2.line(frame, pts[i], pts[j], col, TEAM_LINE_THICKNESS, cv2.LINE_AA)


if "Team A" in user_colors and "Team B" in user_colors:
    team_labs = {"Team A": user_colors["Team A"], "Team B": user_colors["Team B"]}
elif TEAM_LINES:
    print("Learning team colors...")
    team_labs = fit_team_centers(SOURCE)
else:
    team_labs = {}
team_bgr = {name: lab_to_bgr(lab) for name, lab in team_labs.items()}
team_votes = defaultdict(lambda: deque(maxlen=ROLE_VOTES))   # tracker_id -> recent team names
print("Annotating video...")


# ------------------------------------------------------------- ball selection
def pick_ball(candidates):
    """Choose at most one ball from the (low-confidence) candidates.
    - First ball, or after the position was forgotten: the most confident candidate.
    - Otherwise: the candidate closest to the last known position, if it is within
      a plausible distance (the limit grows while the ball is missing).
    - If every candidate is too far away, accept the most confident one only when
      it is at least BALL_TRUST_CONF; otherwise treat the frame as 'no ball'."""
    global last_ball_xy, ball_missing
    if len(candidates) > 0:
        centers = np.column_stack([(candidates.xyxy[:, 0] + candidates.xyxy[:, 2]) / 2,
                                   (candidates.xyxy[:, 1] + candidates.xyxy[:, 3]) / 2])
        conf = candidates.confidence
        idx = None
        if last_ball_xy is None:
            idx = int(np.argmax(conf))
        else:
            d = np.linalg.norm(centers - last_ball_xy, axis=1)
            limit = MAX_JUMP_PX * (1 + min(ball_missing, 5))
            if d.min() <= limit:
                idx = int(np.argmin(d))
            elif conf.max() >= BALL_TRUST_CONF:
                idx = int(np.argmax(conf))
        if idx is not None:
            last_ball_xy, ball_missing = centers[idx], 0
            return candidates[[idx]]
    return sv.Detections.empty()


def register_miss():
    """Call once per frame in which no ball was accepted by any search."""
    global last_ball_xy, ball_missing
    ball_missing += 1
    if ball_missing > BALL_FORGET_FRAMES:
        last_ball_xy = None


# ----------------------------------------------------- fallback ball searches
def ball_candidates(result, offset=(0, 0)):
    """Ball detections from a YOLO result, shifted by offset into full-frame pixels."""
    det = sv.Detections.from_ultralytics(result)
    det = det[np.isin(det.class_id, BALL_IDS) & (det.confidence >= BALL_CONF)]
    if len(det) > 0:
        det.xyxy = det.xyxy + np.array([offset[0], offset[1], offset[0], offset[1]], dtype=float)
    return det


def search_near_last_ball(frame):
    """Option 4: crop around the last known ball position, upscale, run the model again.
    The ball is much bigger relative to the crop than to the full frame."""
    if last_ball_xy is None:
        return sv.Detections.empty()
    h, w = frame.shape[:2]
    half = int(ROI_SIZE / 2 * (1 + min(ball_missing, 3)))   # widen the search as time passes
    cx, cy = int(last_ball_xy[0]), int(last_ball_xy[1])
    x1, y1 = max(cx - half, 0), max(cy - half, 0)
    x2, y2 = min(cx + half, w), min(cy + half, h)
    if x2 - x1 < 32 or y2 - y1 < 32:
        return sv.Detections.empty()
    result = model(frame[y1:y2, x1:x2], imgsz=ROI_IMGSZ, conf=BALL_CONF, verbose=False)[0]
    return ball_candidates(result, (x1, y1))


def tile_origins(length, size, step):
    """Start offsets of overlapping tiles that cover [0, length] including the far edge."""
    if length <= size:
        return [0]
    origins = list(range(0, length - size + 1, step))
    if origins[-1] != length - size:
        origins.append(length - size)
    return origins


def sliced_ball_search(frame):
    """Option 3: run the model on overlapping tiles so the ball gets more pixels."""
    h, w = frame.shape[:2]
    step = max(int(SLICE_SIZE * (1 - SLICE_OVERLAP)), 1)
    tiles, offsets = [], []
    for ty in tile_origins(h, SLICE_SIZE, step):
        for tx in tile_origins(w, SLICE_SIZE, step):
            tiles.append(frame[ty:ty + SLICE_SIZE, tx:tx + SLICE_SIZE])
            offsets.append((tx, ty))
    found = []
    for result, off in zip(model(tiles, imgsz=SLICE_IMGSZ, conf=BALL_CONF, verbose=False), offsets):
        det = ball_candidates(result, off)
        if len(det) > 0:
            found.append(det)
    return sv.Detections.merge(found) if found else sv.Detections.empty()


# ----------------------------------------------------------------- per frame
def callback(frame, idx):
    global ball_color
    result = model(frame, imgsz=1280, conf=min(PERSON_CONF, BALL_CONF), verbose=False)[0]
    detections = sv.Detections.from_ultralytics(result)

    is_person = np.isin(detections.class_id, PERSON_IDS) & (detections.confidence >= PERSON_CONF)
    is_ball = np.isin(detections.class_id, BALL_IDS) & (detections.confidence >= BALL_CONF)
    people = tracker.update_with_detections(detections[is_person])
    ball = pick_ball(detections[is_ball])
    if len(ball) == 0 and ENABLE_ROI_SEARCH:                  # option 4: crop near last position
        ball = pick_ball(search_near_last_ball(frame))
    if len(ball) == 0 and ENABLE_SLICED_SEARCH and idx % SLICE_EVERY_N == 0:   # option 3: tiles
        ball = pick_ball(sliced_ball_search(frame))
    if len(ball) == 0:
        register_miss()

    frame = frame.copy()
    # near = players_near_ball(people, ball, BALL_RADIUS_PX)   # near-ball detection (commented out)
    near = {}                     # no one is "near": uncomment the line above to re-enable
    nearby_count = 0
    ref_feet = []                 # feet positions of referees seen this frame
    team_members = defaultdict(list)   # team name -> feet positions of its players this frame
    ball_visible = len(ball) > 0
    ball_xy = (int((ball.xyxy[0, 0] + ball.xyxy[0, 2]) / 2),
               int((ball.xyxy[0, 1] + ball.xyxy[0, 3]) / 2)) if ball_visible else None

    # ---- people: each drawn in its own jersey color, referee labeled
    for i, (box, tid, conf) in enumerate(zip(people.xyxy, people.tracker_id, people.confidence)):
        color_state[tid] = smooth(color_state.get(tid), dominant_bgr(frame, box, torso=True))
        bgr = color_state[tid] if color_state[tid] is not None else np.array([255, 255, 255.0])

        # referee vote, smoothed over recent frames to avoid flicker
        class_id = int(people.class_id[i])
        matched = match_user_color(bgr)   # "REF" / "Team A" / "Team B" / None
        if "REF" in user_colors or REF_CLASS_IDS:
            role_votes[tid].append(matched == "REF" or class_id in REF_CLASS_IDS)
        else:
            role_votes[tid].append(looks_like_referee(bgr))
        is_ref = sum(role_votes[tid]) > len(role_votes[tid]) / 2
        if is_ref:
            role = "REF"
        elif matched in ("Team A", "Team B"):
            role = matched
        else:
            role = str(model.names.get(class_id, "player"))

        # team for the teammate lines (referees and goalkeepers are left out)
        if team_labs and not is_ref and class_id not in GK_CLASS_IDS:
            lab = lab_of(bgr)
            team_votes[tid].append(min(team_labs, key=lambda k: np.linalg.norm(team_labs[k] - lab)))
            team_members[Counter(team_votes[tid]).most_common(1)[0][0]].append(feet_of(box))

        pos = center_bottom(box)
        if history[tid]:
            distance[tid] += float(np.linalg.norm(pos - history[tid][-1]))
        history[tid].append(pos)

        is_near = i in near and (INCLUDE_REFEREE_NEAR or not is_ref)
        if is_near:
            nearby_count += 1
        text = (f"{role} #{tid} {color_name(bgr)} {speed_kmh(history[tid]):.1f}km/h "
                f"{distance[tid]:.0f}m {conf:.2f}")
        if is_near:
            text += f" NEAR {near[i]:.0f}px"

        det = people[i]
        if is_ref:
            # referee: always highlighted, regardless of distance to the ball
            ref_feet.append(feet_of(box))
            frame = highlight_player(frame, box, color=REF_HIGHLIGHT_BGR)
            draw_bgr = np.array(REF_HIGHLIGHT_BGR, dtype=float)
            thickness = 5
        elif is_near:
            # inside the radius: highlight color, filled ellipse, line to the ball
            frame = highlight_player(frame, box, ball_xy)
            draw_bgr = np.array(HIGHLIGHT_BGR, dtype=float)
            thickness = 5
        else:
            # outside the radius: own jersey color, thin (when a ball is visible) so it recedes
            draw_bgr = bgr
            thickness = 4 if is_ref else (1 if ball_visible else 2)
        frame = sv.EllipseAnnotator(color=as_sv_color(draw_bgr), thickness=thickness).annotate(frame, det)
        # frame = draw_label(frame, det, text, draw_bgr, sv.Position.BOTTOM_CENTER)  # player label (commented out)

    # ---- lines between teammates (same team / jersey color)
    if TEAM_LINES:
        for team, pts in team_members.items():
            draw_team_links(frame, pts, team_bgr[team])

    # ---- ball: drawn in its own color too
    if len(ball) > 0:
        ball_color = smooth(ball_color, dominant_bgr(frame, ball.xyxy[0], torso=False))
        bgr = ball_color if ball_color is not None else np.array([255, 255, 255.0])
        ball_history.append(center(ball.xyxy[0]))
        text = (f"ball {color_name(bgr)} {speed_kmh(ball_history):.0f}km/h "
                f"{ball.confidence[0]:.2f}")
        # line(s) from each referee to the ball, then the constant ball highlight on top
        for rf in ref_feet:
            frame = connect(frame, rf, ball_xy, REF_HIGHLIGHT_BGR)
        frame = highlight_ball(frame, ball.xyxy[0])
        frame = sv.BoxAnnotator(color=as_sv_color(bgr), thickness=2).annotate(frame, ball)
        frame = draw_label(frame, ball, text, bgr, sv.Position.TOP_CENTER)

        # radius circle around the ball + count of nearby players (commented out)
        # cx = int((ball.xyxy[0, 0] + ball.xyxy[0, 2]) / 2)
        # cy = int((ball.xyxy[0, 1] + ball.xyxy[0, 3]) / 2)
        # cv2.circle(frame, (cx, cy), int(BALL_RADIUS_PX), HIGHLIGHT_BGR, 2, cv2.LINE_AA)
        # cv2.putText(frame, f"Players near ball: {nearby_count}", (16, 32),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        # cv2.putText(frame, f"Players near ball: {nearby_count}", (16, 32),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    return frame


sv.process_video(source_path=SOURCE, target_path=TARGET, show_progress=True, callback=callback)
