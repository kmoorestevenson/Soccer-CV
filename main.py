
"""
Minimal soccer detection + metrics, with each object drawn in its own detected color
and referees labeled.
 
Per object: role (player / REF), dominant color, color name, speed (km/h),
distance (m), confidence.
 
Usage: python minimal_metrics.py video-clip-1.mp4 video-clip-1-annotated.mp4
Requires: pip install ultralytics supervision opencv-python numpy
"""
import sys
from collections import Counter, defaultdict, deque
 
import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
 
SOURCE = sys.argv[1] if len(sys.argv) > 1 else "video-clip-1.mp4"
TARGET = sys.argv[2] if len(sys.argv) > 2 else "video-clip-1-annotated.mp4"
 
PERSON_IDS = [1, 2, 3]        # your model's class ids for people (players, referee, ...)
BALL_IDS = [0]                # your model's class id for the ball
PIXELS_PER_METER = 10.0       # ROUGH: only meaningful for a fixed camera; calibrate for real units
WINDOW = 5                    # frames used to estimate speed
COLOR_EMA = 0.2               # how fast an object's color estimate adapts (0-1)
ROLE_VOTES = 30               # frames of history for the referee/player vote
BALL_RADIUS_PX = 150          # "near the ball" radius, in pixels (tune for your footage)
INCLUDE_REFEREE_NEAR = False  # count the referee in the nearby-players total?
HIGHLIGHT_BGR = (255, 0, 255) # color used to highlight players inside the radius (BGR)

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
 
 
def highlight_player(frame, box, ball_xy):
    """Translucent filled ellipse at the player's feet plus a line to the ball."""
    x1, _, x2, y2 = (int(v) for v in box)
    w = x2 - x1
    feet = ((x1 + x2) // 2, y2)
    overlay = frame.copy()
    cv2.ellipse(overlay, feet, (max(int(w * 0.6), 8), max(int(w * 0.2), 4)),
                0, 0, 360, HIGHLIGHT_BGR, -1, cv2.LINE_AA)
    frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
    if ball_xy is not None:
        cv2.line(frame, feet, ball_xy, HIGHLIGHT_BGR, 1, cv2.LINE_AA)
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
 
 
# If the model has a class named "referee", use it directly; otherwise fall back
# to jersey-color clustering.
REF_CLASS_IDS = [i for i, n in model.names.items() if "referee" in str(n).lower()]
print("Model classes:", model.names)
if REF_CLASS_IDS:
    centers, referee_cluster = None, None
    print("Using the model's referee class:", REF_CLASS_IDS)
else:
    print("Pass 1: learning jersey colors...")
    centers, referee_cluster = fit_referee_clusters(SOURCE)
print("Annotating video...")
 
 
# ----------------------------------------------------------------- per frame
def callback(frame, _):
    global ball_color
    result = model(frame, imgsz=1280, conf=0.25, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(result)
 
    people = tracker.update_with_detections(detections[np.isin(detections.class_id, PERSON_IDS)])
    ball = detections[np.isin(detections.class_id, BALL_IDS)]
    if len(ball) > 0:  # keep the most confident ball only
        ball = ball[[int(np.argmax(ball.confidence))]]
 
    frame = frame.copy()
    near = players_near_ball(people, ball, BALL_RADIUS_PX)
    nearby_count = 0
    ball_visible = len(ball) > 0
    ball_xy = (int((ball.xyxy[0, 0] + ball.xyxy[0, 2]) / 2),
               int((ball.xyxy[0, 1] + ball.xyxy[0, 3]) / 2)) if ball_visible else None
 
    # ---- people: each drawn in its own jersey color, referee labeled
    for i, (box, tid, conf) in enumerate(zip(people.xyxy, people.tracker_id, people.confidence)):
        color_state[tid] = smooth(color_state.get(tid), dominant_bgr(frame, box, torso=True))
        bgr = color_state[tid] if color_state[tid] is not None else np.array([255, 255, 255.0])
 
        # referee vote, smoothed over recent frames to avoid flicker
        class_id = int(people.class_id[i])
        if REF_CLASS_IDS:
            role_votes[tid].append(class_id in REF_CLASS_IDS)
        else:
            role_votes[tid].append(looks_like_referee(bgr))
        is_ref = sum(role_votes[tid]) > len(role_votes[tid]) / 2
        role = "REF" if is_ref else str(model.names.get(class_id, "player"))
 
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
        if is_near:
            # inside the radius: highlight color, filled ellipse, line to the ball
            frame = highlight_player(frame, box, ball_xy)
            draw_bgr = np.array(HIGHLIGHT_BGR, dtype=float)
            thickness = 5
        else:
            # outside the radius: own jersey color, thin (when a ball is visible) so it recedes
            draw_bgr = bgr
            thickness = 4 if is_ref else (1 if ball_visible else 2)
        #frame = sv.EllipseAnnotator(color=as_sv_color(draw_bgr), thickness=thickness).annotate(frame, det)
        #frame = draw_label(frame, det, text, draw_bgr, sv.Position.BOTTOM_CENTER)
 
    # ---- ball: drawn in its own color too
    if len(ball) > 0:
        ball_color = smooth(ball_color, dominant_bgr(frame, ball.xyxy[0], torso=False))
        bgr = ball_color if ball_color is not None else np.array([255, 255, 255.0])
        ball_history.append(center(ball.xyxy[0]))
        text = (f"ball {color_name(bgr)} {speed_kmh(ball_history):.0f}km/h "
                f"{ball.confidence[0]:.2f}")
        frame = sv.BoxAnnotator(color=as_sv_color(bgr), thickness=2).annotate(frame, ball)
        frame = draw_label(frame, ball, text, bgr, sv.Position.TOP_CENTER)
 
        # radius circle around the ball + count of nearby players
        cx = int((ball.xyxy[0, 0] + ball.xyxy[0, 2]) / 2)
        cy = int((ball.xyxy[0, 1] + ball.xyxy[0, 3]) / 2)
        cv2.circle(frame, (cx, cy), int(BALL_RADIUS_PX), HIGHLIGHT_BGR, 2, cv2.LINE_AA)
        cv2.putText(frame, f"Players near ball: {nearby_count}", (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, f"Players near ball: {nearby_count}", (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
 
    return frame
 
 
sv.process_video(source_path=SOURCE, target_path=TARGET, show_progress=True, callback=callback)
 