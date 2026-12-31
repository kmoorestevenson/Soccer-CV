"""Detection back-ends. Every detector exposes detect(frame_bgr) -> list[Det] and has_referee (bool).

Labels: player, goalkeeper, referee, ball.
  * UltralyticsDetector - native .pt (YOLO11/YOLO26/...; needs `pip install -U ultralytics`)
  * YoloOnnxDetector    - .onnx exported from such a model (classic [1,4+nc,N] or end-to-end [1,N,6] output)
  * ColorBlobDetector   - weights-free test baseline
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

import cv2
import numpy as np

PLAYER, GOALKEEPER, REFEREE, BALL = "player", "goalkeeper", "referee", "ball"
PERSON_LABELS = (PLAYER, GOALKEEPER, REFEREE)

_NAME_TO_LABEL = {
    "ball": BALL, "sports ball": BALL, "soccer ball": BALL, "football": BALL,
    "player": PLAYER, "person": PLAYER, "players": PLAYER,
    "goalkeeper": GOALKEEPER, "goalie": GOALKEEPER, "gk": GOALKEEPER, "keeper": GOALKEEPER,
    "referee": REFEREE, "ref": REFEREE, "referees": REFEREE, "official": REFEREE,
}
DEFAULT_CONF = {PLAYER: 0.35, GOALKEEPER: 0.35, REFEREE: 0.35, BALL: 0.10}


@dataclass
class Det:
    box: np.ndarray  # x1, y1, x2, y2 (pixels)
    score: float
    label: str


def class_map_from_names(names) -> dict[int, str]:
    """Model class names ({0:'ball',1:'goalkeeper',...} or list) -> {class_id: label}; unknown names ignored."""
    items = names.items() if isinstance(names, dict) else enumerate(names)
    out = {int(i): _NAME_TO_LABEL[str(n).strip().lower()] for i, n in items if str(n).strip().lower() in _NAME_TO_LABEL}
    if not out:
        raise ValueError(f"none of the model class names {list(names)} map to player/goalkeeper/referee/ball; "
                         "pass --class-map '0:ball,1:goalkeeper,...'")
    return out


def parse_class_map(text: str) -> dict[int, str]:
    """'0:ball,1:goalkeeper,2:player,3:referee' -> {0:'ball',...}"""
    out = {}
    for part in text.split(","):
        k, v = part.split(":")
        v = v.strip().lower()
        v = _NAME_TO_LABEL.get(v, v)
        if v not in (PLAYER, GOALKEEPER, REFEREE, BALL):
            raise ValueError(f"class must be player/goalkeeper/referee/ball, got {v!r}")
        out[int(k)] = v
    return out


def suppress_duplicate_people(dets: list[Det], iou=0.7) -> list[Det]:
    """The same person can be reported as both 'player' and 'goalkeeper': keep the higher-scoring box."""
    people = [d for d in dets if d.label in PERSON_LABELS]
    if len(people) < 2:
        return dets
    xywh = [[float(d.box[0]), float(d.box[1]), float(d.box[2] - d.box[0]), float(d.box[3] - d.box[1])] for d in people]
    keep = set(int(i) for i in np.array(cv2.dnn.NMSBoxes(xywh, [float(d.score) for d in people], 0.0, iou)).reshape(-1))
    kept = {id(people[i]) for i in keep}
    return [d for d in dets if d.label == BALL or id(d) in kept]


BODY_UPPER_FRAC, BODY_MIN_H = 0.65, 20


def on_body_mask(ball_boxes, person_boxes, upper_frac=BODY_UPPER_FRAC, min_h=BODY_MIN_H):
    """True for each ball box whose centre lies on the upper part of a person (head, shirt, shorts).

    Shorts logos and numbers are a common false 'ball'. A ball at a player's feet sits in the bottom third of
    the person box, so it is kept. Tiny far-away boxes (< min_h px) are ignored: their boxes are too coarse.
    """
    bb = np.asarray(ball_boxes, float).reshape(-1, 4)
    pb = np.asarray(person_boxes, float).reshape(-1, 4)
    pb = pb[(pb[:, 3] - pb[:, 1]) >= min_h]
    if not len(bb) or not len(pb):
        return np.zeros(len(bb), bool)
    cx, cy = (bb[:, 0] + bb[:, 2]) / 2, (bb[:, 1] + bb[:, 3]) / 2
    inside = ((cx[:, None] >= pb[None, :, 0]) & (cx[:, None] <= pb[None, :, 2]) & (cy[:, None] >= pb[None, :, 1])
              & (cy[:, None] <= (pb[:, 1] + upper_frac * (pb[:, 3] - pb[:, 1]))[None, :]))
    return inside.any(1)


def grass_centre_mask(frame, ball_boxes, min_fill=0.15):
    """True for each ball box whose centre is (almost) all grass.

    Painted pitch markings (e.g. a stretch of the centre-circle arc) are a common false 'ball': the line runs
    along the edge of the box and its middle is plain turf. A real ball fills the middle of its box, even when it
    is only ~8 px wide. The fill is measured inside an ellipse of 60% of the box radius.
    """
    bb = np.asarray(ball_boxes, float).reshape(-1, 4)
    H, W = frame.shape[:2]
    out = np.zeros(len(bb), bool)
    for i, (x1, y1, x2, y2) in enumerate(bb):
        x1, y1 = max(int(round(x1)), 0), max(int(round(y1)), 0)
        x2, y2 = min(int(round(x2)), W), min(int(round(y2)), H)
        if x2 - x1 < 3 or y2 - y1 < 3:
            continue
        hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        h, w = hsv.shape[:2]
        yy, xx = np.mgrid[:h, :w]
        disk = ((xx - (w - 1) / 2) / (w / 2)) ** 2 + ((yy - (h - 1) / 2) / (h / 2)) ** 2 <= 0.36
        grass = (hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 40)
        out[i] = (~grass & disk).sum() < min_fill * max(disk.sum(), 1)
    return out


def drop_balls_on_bodies(dets: list[Det]) -> list[Det]:
    """Det-list version of on_body_mask."""
    balls = [d for d in dets if d.label == BALL]
    if not balls:
        return dets
    bad = on_body_mask([d.box for d in balls], [d.box for d in dets if d.label in PERSON_LABELS])
    drop = {id(d) for d, b in zip(balls, bad) if b}
    return [d for d in dets if id(d) not in drop]


def _tile_origins(w, h, S, overlap=0.25):
    step = max(int(S * (1 - overlap)), 1)
    xs = sorted({min(x, max(w - S, 0)) for x in range(0, max(w - S, 0) + step, step)})
    ys = sorted({min(y, max(h - S, 0)) for y in range(0, max(h - S, 0) + step, step)})
    return [(x, y) for y in ys for x in xs]


class _Base:
    has_referee = False

    def _finish(self, per_label):
        """per_label: {label: (boxes[N,4], scores[N])} -> NMS per label -> list[Det]."""
        dets = []
        for label, (boxes, scores) in per_label.items():
            if len(boxes) == 0:
                continue
            xywh = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in boxes]
            keep = cv2.dnn.NMSBoxes(xywh, [float(s) for s in scores], self.conf[label], 0.5)
            for i in np.array(keep).reshape(-1):
                dets.append(Det(np.asarray(boxes[i], float), float(scores[i]), label))
        return drop_balls_on_bodies(suppress_duplicate_people(dets))


class UltralyticsDetector(_Base):
    """Native .pt via ultralytics. Class map comes from the model's own names (ball/goalkeeper/player/referee).

    ball_fallback_imgsz: if the main pass found no ball, re-run the full frame at this (smaller) size and keep only
    balls (0 = off). On zoomed-in shots the ball is much bigger than in the wide-angle training images and the
    1280 pass misses it, while a 640 pass finds it; it is also far cheaper than tiling.
    ball_tiles: if both passes found no ball, re-run on native-resolution tiles (tile = training size) and keep
    only balls. Slow (~8 extra passes per frame); on real VEO footage it added little over the 1280 pass.
    """

    def __init__(self, weights, imgsz=1280, conf=None, class_map=None, ball_tiles=False, tile_size=640,
                 device=None, half=False, ball_fallback_imgsz=640):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise SystemExit("loading a .pt needs ultralytics: pip install -U ultralytics   (this checkpoint was "
                             "trained with ultralytics 8.4.x / YOLO26, so older versions cannot load it)") from e
        self.model = YOLO(weights)
        self.class_map = class_map or class_map_from_names(self.model.names)
        self.has_referee = REFEREE in self.class_map.values()
        self.conf = dict(DEFAULT_CONF, **(conf or {}))
        self.imgsz, self.ball_tiles, self.tile_size = imgsz, ball_tiles, tile_size
        self.ball_fallback_imgsz = ball_fallback_imgsz
        self.device, self.half = device, half

    def _run(self, img, imgsz, only_ball=False):
        r = self.model.predict(img, imgsz=imgsz, conf=min(self.conf.values()), verbose=False,
                               device=self.device, half=self.half)[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        sc = r.boxes.conf.cpu().numpy()
        cl = r.boxes.cls.cpu().numpy().astype(int)
        out = {}
        for c, label in self.class_map.items():
            if only_ball and label != BALL:
                continue
            m = (cl == c) & (sc >= self.conf[label])
            if m.any():
                out[label] = (xyxy[m], sc[m])
        return out

    def detect(self, frame):
        per = self._run(frame, self.imgsz)
        people = [per[lb][0] for lb in PERSON_LABELS if lb in per]
        people = np.concatenate(people) if people else np.zeros((0, 4))

        def off_body(found):  # drop balls on a player's upper body or on plain grass (pitch markings)
            if BALL in found:
                keep = ~on_body_mask(found[BALL][0], people) & ~grass_centre_mask(frame, found[BALL][0])
                if keep.any():
                    found[BALL] = (found[BALL][0][keep], found[BALL][1][keep])
                else:
                    del found[BALL]
            return found

        off_body(per)
        if self.ball_fallback_imgsz and self.ball_fallback_imgsz != self.imgsz and BALL not in per:
            fb = off_body(self._run(frame, self.ball_fallback_imgsz, only_ball=True))
            if BALL in fb:
                per[BALL] = fb[BALL]
        if self.ball_tiles and BALL not in per:
            h, w = frame.shape[:2]
            S = self.tile_size
            if w > S or h > S:
                bs, ss = [], []
                for x0, y0 in _tile_origins(w, h, S):
                    t = self._run(frame[y0:y0 + S, x0:x0 + S], S, only_ball=True)
                    if BALL in t:
                        b = t[BALL][0] + [x0, y0, x0, y0]
                        keep = ~on_body_mask(b, people) & ~grass_centre_mask(frame, b)
                        bs.append(b[keep])
                        ss.append(t[BALL][1][keep])
                if bs:
                    per[BALL] = (np.concatenate(bs), np.concatenate(ss))
        return self._finish(per)


class YoloOnnxDetector(_Base):
    """ONNX export. Handles both output layouts:
       classic     [1, 4+nc, N]  (cx, cy, w, h, class scores...)  -> NMS applied here
       end-to-end  [1, N, 6]     (x1, y1, x2, y2, score, class)   -> YOLO26 / `end2end` exports, already NMS-free
    Class map is read from the ONNX metadata ('names') when present."""

    def __init__(self, weights, class_map=None, imgsz=None, conf=None, ball_tiles=False, ball_fallback_imgsz=640):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(weights, providers=ort.get_available_providers())
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        side = inp.shape[2]
        self.size = int(side) if isinstance(side, int) else int(imgsz or 1280)
        if class_map is None:
            try:
                names = ast.literal_eval(self.sess.get_modelmeta().custom_metadata_map["names"])
                class_map = class_map_from_names(names)
            except Exception:
                class_map = {0: PLAYER, 32: BALL}  # COCO fallback
        self.class_map = class_map
        self.has_referee = REFEREE in class_map.values()
        self.conf = dict(DEFAULT_CONF, **(conf or {}))
        self.ball_tiles = ball_tiles
        self.ball_fallback_imgsz = ball_fallback_imgsz

    def _decode(self, out, r, left, top):
        """Raw model output (with batch dim) -> {label: (boxes xyxy in source-image px, scores)}."""
        out = out[0]
        res = {}
        if out.ndim == 2 and out.shape[1] == 6 and out.shape[0] <= 2000:  # end-to-end rows
            xyxy, sc, cl = out[:, :4], out[:, 4], out[:, 5].astype(int)
            for cid, label in self.class_map.items():
                m = (cl == cid) & (sc >= self.conf[label])
                if m.any():
                    b = (xyxy[m] - [left, top, left, top]) / r
                    res.setdefault(label, []).append((b, sc[m]))
        else:  # classic
            if out.shape[0] < out.shape[1]:
                out = out.T
            xywh, scores = out[:, :4], out[:, 4:]
            for cid, label in self.class_map.items():
                s = scores[:, cid]
                m = s >= self.conf[label]
                if m.any():
                    b = xywh[m]
                    x1 = (b[:, 0] - b[:, 2] / 2 - left) / r
                    y1 = (b[:, 1] - b[:, 3] / 2 - top) / r
                    x2 = (b[:, 0] + b[:, 2] / 2 - left) / r
                    y2 = (b[:, 1] + b[:, 3] / 2 - top) / r
                    res.setdefault(label, []).append((np.stack([x1, y1, x2, y2], 1), s[m]))
        return res

    def _infer(self, img, eff_size=None):
        """eff_size < model input size: shrink the image as if the model ran at eff_size (padded canvas)."""
        h, w = img.shape[:2]
        r = min(self.size / h, self.size / w)
        if eff_size:
            r = min(r, eff_size / max(h, w))
        nh, nw = int(round(h * r)), int(round(w * r))
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0
        return self._decode(self.sess.run(None, {self.in_name: blob})[0], r, left, top)

    @staticmethod
    def _merge(a, b, offset=(0, 0)):
        for label, parts in b.items():
            for bx, sc in parts:
                a.setdefault(label, []).append((bx + [offset[0], offset[1], offset[0], offset[1]], sc))

    def detect(self, frame):
        h, w = frame.shape[:2]
        raw = self._infer(frame)
        people = [b for lb in PERSON_LABELS for b, _ in raw.get(lb, [])]
        people = np.concatenate(people) if people else np.zeros((0, 4))

        def off_body(found):  # drop balls on a player's upper body or on plain grass (pitch markings)
            parts = [(b[k], s[k]) for b, s in found.get(BALL, [])
                     for k in [~on_body_mask(b, people) & ~grass_centre_mask(frame, b)] if k.any()]
            if parts:
                found[BALL] = parts
            else:
                found.pop(BALL, None)
            return found

        off_body(raw)
        fb = self.ball_fallback_imgsz
        if fb and fb < self.size and BALL not in raw:
            t = off_body(self._infer(frame, fb))
            if BALL in t:
                raw[BALL] = t[BALL]
        if self.ball_tiles and BALL not in raw and (w > self.size or h > self.size):
            S = self.size
            for x0, y0 in _tile_origins(w, h, S):
                t = self._infer(frame[y0:y0 + S, x0:x0 + S])
                if BALL in t:
                    self._merge(raw, {BALL: t[BALL]}, (x0, y0))
            off_body(raw)
        per = {lb: (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
               for lb, parts in raw.items()}
        return self._finish(per)


class CombinedDetector:
    """People (players, goalkeepers, referees) from one model, the ball from a separate ball-only model.

    The ball-only model ("weights (3).pt", Dec 2026) was trained in Roboflow on images stretched to a square, so by
    default the whole frame is squashed to ball_imgsz x ball_imgsz (no letterbox) and the boxes are scaled back.
    Fed the frame letterboxed instead, it finds far less on VEO footage. squash=False letterboxes as usual.
    Balls on a player's upper body or on plain grass are dropped, as for the single-model detectors.
    keep_people_ball: when the ball model finds nothing, fall back to the people model's own ball (off by default:
    on an unseen Hudl game only ~30% of model 4's ball hits were real, against ~92% for the ball-only model).
    """

    def __init__(self, people, ball_weights, ball_imgsz=1280, ball_conf=0.25, squash=True, device=None,
                 keep_people_ball=False):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise SystemExit("loading a .pt needs ultralytics: pip install -U ultralytics") from e
        self.people = people
        self.has_referee = people.has_referee
        self.ball_model = YOLO(ball_weights)
        cmap = class_map_from_names(self.ball_model.names)
        self.ball_ids = [c for c, lb in cmap.items() if lb == BALL]
        if not self.ball_ids:
            raise SystemExit(f"{ball_weights} has no ball class (names: {self.ball_model.names})")
        self.ball_imgsz, self.ball_conf, self.squash = ball_imgsz, ball_conf, squash
        self.device, self.keep_people_ball = device, keep_people_ball

    def detect_balls(self, frame):
        """Ball boxes (N,4) in frame pixels and their scores, before any filtering."""
        h, w = frame.shape[:2]
        S = self.ball_imgsz
        img = cv2.resize(frame, (S, S), interpolation=cv2.INTER_LINEAR) if self.squash else frame
        r = self.ball_model.predict(img, imgsz=S, conf=self.ball_conf, verbose=False, device=self.device)[0]
        xyxy = r.boxes.xyxy.cpu().numpy().reshape(-1, 4)
        sc = r.boxes.conf.cpu().numpy()
        m = np.isin(r.boxes.cls.cpu().numpy().astype(int), self.ball_ids)
        xyxy, sc = xyxy[m], sc[m]
        if self.squash and len(xyxy):
            xyxy = xyxy * [w / S, h / S, w / S, h / S]
        return xyxy, sc

    def detect(self, frame):
        dets = self.people.detect(frame)
        people = [d for d in dets if d.label in PERSON_LABELS]
        own_balls = [d for d in dets if d.label == BALL]
        boxes, scores = self.detect_balls(frame)
        if len(boxes):
            pb = np.array([d.box for d in people]).reshape(-1, 4)
            keep = ~on_body_mask(boxes, pb) & ~grass_centre_mask(frame, boxes)
            boxes, scores = boxes[keep], scores[keep]
        balls = []
        if len(boxes):
            xywh = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in boxes]
            for i in np.array(cv2.dnn.NMSBoxes(xywh, [float(s) for s in scores], self.ball_conf, 0.5)).reshape(-1):
                balls.append(Det(np.asarray(boxes[i], float), float(scores[i]), BALL))
        elif self.keep_people_ball:
            balls = own_balls
        return people + balls


def make_detector(weights, class_map=None, imgsz=None, conf=None, ball_tiles=False, device=None, ball_fallback_imgsz=640,
                  ball_weights=None, ball_imgsz=1280, ball_conf=0.25, ball_squash=True, keep_people_ball=False):
    """Pick the backend from the file extension. With ball_weights, the ball comes from that ball-only model."""
    if ball_weights:  # the people model's own ball passes are wasted work then, unless they are the fallback
        if not keep_people_ball:
            ball_tiles, ball_fallback_imgsz = False, 0
    if str(weights).lower().endswith(".onnx"):
        det = YoloOnnxDetector(weights, class_map, imgsz, conf, ball_tiles, ball_fallback_imgsz)
    else:
        det = UltralyticsDetector(weights, imgsz or 1280, conf, class_map, ball_tiles, device=device,
                                  ball_fallback_imgsz=ball_fallback_imgsz)
    if ball_weights:
        return CombinedDetector(det, ball_weights, ball_imgsz, ball_conf, ball_squash, device, keep_people_ball)
    return det


class ColorBlobDetector(_Base):
    """Weights-free baseline: players = non-green blobs on the pitch, ball = small round white blob.

    Good enough to exercise the whole pipeline on clean footage / synthetic clips. It is NOT a
    substitute for a trained detector on real matches (white lines, ads, shadows, crowds).
    """

    def __init__(self, min_player_area=120, ball_area=(18, 500)):
        self.min_player_area = min_player_area
        self.ball_area = ball_area
        self.k5 = np.ones((5, 5), np.uint8)
        self.k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def detect(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (30, 40, 30), (90, 255, 255))
        closed = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        field = np.zeros_like(green)
        total = green.shape[0] * green.shape[1]
        for c in cnts:
            if cv2.contourArea(c) > 0.05 * total:
                cv2.fillConvexPoly(field, cv2.convexHull(c), 255)
        fg = cv2.bitwise_and(field, cv2.bitwise_not(green))

        dets = []
        white = cv2.inRange(hsv, (0, 0, 190), (180, 70, 255))
        ball_mask = cv2.morphologyEx(cv2.bitwise_and(white, field), cv2.MORPH_OPEN, self.k3)
        n, _, st, _ = cv2.connectedComponentsWithStats(ball_mask, connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if not (self.ball_area[0] <= a <= self.ball_area[1]):
                continue
            if not (0.6 <= w / max(h, 1) <= 1.6) or a / float(w * h) < 0.6:
                continue
            dets.append(Det(np.array([x, y, x + w, y + h], float), 0.5 + 0.5 * min(a / (w * h), 1.0), BALL))

        pm = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k5)
        n, _, st, _ = cv2.connectedComponentsWithStats(pm, connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < self.min_player_area or h < 1.2 * w:
                continue
            dets.append(Det(np.array([x, y, x + w, y + h], float), 0.9, PLAYER))
        return dets
