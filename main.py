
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
TARGET = sys.argv[2] if len(sys.argv) > 2 else "video-clip-1-annotated.mp4"
 
PERSON = [1,2,3]
BALL = 0  # COCO class ids
PIXELS_PER_METER = 10.0       # ROUGH: only meaningful for a fixed camera; calibrate for real units
WINDOW = 5                    # frames used to estimate speed
COLOR_EMA = 0.2               # how fast an object's color estimate adapts (0-1)
ROLE_VOTES = 30               # frames of history for the referee/player vote
 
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
        for box in det.xyxy[np.isin(det.class_id, PERSON)]:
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
 
 
print("Pass 1: learning jersey colors...")
centers, referee_cluster = fit_referee_clusters(SOURCE)
print("Pass 2: annotating video...")
 
 
# ----------------------------------------------------------------- per frame
def callback(frame, _):
    global ball_color
    result = model(frame, imgsz=1280, conf=0.20, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(result)
 
    people = tracker.update_with_detections(detections[np.isin(detections.class_id, PERSON)])
    ball = detections[np.isin(detections.class_id, BALL)]
    if len(ball) > 0:  # keep the most confident ball only
        ball = ball[[int(np.argmax(ball.confidence))]]
 
    frame = frame.copy()
 
    # ---- people: each drawn in its own jersey color, referee labeled
    for i, (box, tid, conf) in enumerate(zip(people.xyxy, people.tracker_id, people.confidence)):
        color_state[tid] = smooth(color_state.get(tid), dominant_bgr(frame, box, torso=True))
        bgr = color_state[tid] if color_state[tid] is not None else np.array([255, 255, 255.0])
 
        # referee vote, smoothed over recent frames to avoid flicker
        role_votes[tid].append(looks_like_referee(bgr))
        is_ref = sum(role_votes[tid]) > len(role_votes[tid]) / 2
        role = "REF" if is_ref else "player"
 
        pos = center_bottom(box)
        if history[tid]:
            distance[tid] += float(np.linalg.norm(pos - history[tid][-1]))
        history[tid].append(pos)
 
        text = (f"{role} #{tid} {color_name(bgr)} {speed_kmh(history[tid]):.1f}km/h "
                f"{distance[tid]:.0f}m {conf:.2f}")
 
        det = people[i]
        frame = sv.EllipseAnnotator(color=as_sv_color(bgr), thickness=4 if is_ref else 2).annotate(frame, det)
        frame = draw_label(frame, det, text, bgr, sv.Position.BOTTOM_CENTER)
 
    # ---- ball: drawn in its own color too
    if len(ball) > 0:
        ball_color = smooth(ball_color, dominant_bgr(frame, ball.xyxy[0], torso=False))
        bgr = ball_color if ball_color is not None else np.array([255, 255, 255.0])
        ball_history.append(center(ball.xyxy[0]))
        text = (f"ball {color_name(bgr)} {speed_kmh(ball_history):.0f}km/h "
                f"{ball.confidence[0]:.2f}")
        frame = sv.BoxAnnotator(color=as_sv_color(bgr), thickness=2).annotate(frame, ball)
        frame = draw_label(frame, ball, text, bgr, sv.Position.TOP_CENTER)
 
    return frame
 
 
sv.process_video(source_path=SOURCE, target_path=TARGET, show_progress=True, callback=callback)
 