"""
Finding the ball in each frame.

The model runs at a low ball confidence, so there are often several candidates (the ball,
white cleats, line marks). BallFinder keeps the last accepted ball position and:
  1. picks the candidate closest to it (within a plausible jump),
  2. if none, re-runs the model on an upscaled crop around that position,
  3. if still none, on every Nth frame runs it on overlapping tiles of the whole frame.
(ball_track.py then bridges short gaps and builds the coverage report.)
"""
import numpy as np
import supervision as sv

import config as cfg
import model_classes


class BallFinder:
    def __init__(self, model):
        self.model = model
        self.ball_ids = model_classes.ball_ids(model)
        self.last_xy = None       # last accepted ball center (px)
        self.missing = 0          # consecutive frames without an accepted ball

    # ------------------------------------------------------------------ selection
    def _pick(self, candidates):
        """Choose at most one ball from the (low-confidence) candidates.
        - First ball, or after the position was forgotten: the most confident candidate.
        - Otherwise: the candidate closest to the last known position, if it is within
          a plausible distance (the limit grows while the ball is missing).
        - If every candidate is too far away, accept the most confident one only when
          it is at least BALL_TRUST_CONF; otherwise treat the frame as 'no ball'."""
        if len(candidates) > 0:
            centers = np.column_stack([(candidates.xyxy[:, 0] + candidates.xyxy[:, 2]) / 2,
                                       (candidates.xyxy[:, 1] + candidates.xyxy[:, 3]) / 2])
            conf = candidates.confidence
            idx = None
            if self.last_xy is None:
                idx = int(np.argmax(conf))
            else:
                d = np.linalg.norm(centers - self.last_xy, axis=1)
                limit = cfg.MAX_JUMP_PX * (1 + min(self.missing, 5))
                if d.min() <= limit:
                    idx = int(np.argmin(d))
                elif conf.max() >= cfg.BALL_TRUST_CONF:
                    idx = int(np.argmax(conf))
            if idx is not None:
                self.last_xy, self.missing = centers[idx], 0
                return candidates[[idx]]
        return sv.Detections.empty()

    def _register_miss(self):
        """Once per frame in which no ball was accepted by any search."""
        self.missing += 1
        if self.missing > cfg.BALL_FORGET_FRAMES:
            self.last_xy = None

    def follow(self, xy):
        """Centre the next search on a predicted position (used while the ball is bridged)."""
        self.last_xy = np.array(xy)

    # ------------------------------------------------------------ fallback searches
    def _candidates(self, result, offset=(0, 0)):
        """Ball detections from a YOLO result, shifted by offset into full-frame pixels."""
        det = sv.Detections.from_ultralytics(result)
        det = det[np.isin(det.class_id, self.ball_ids) & (det.confidence >= cfg.BALL_CONF)]
        if len(det) > 0:
            det.xyxy = det.xyxy + np.array([offset[0], offset[1], offset[0], offset[1]], dtype=float)
        return det

    def _search_near_last(self, frame):
        """Crop around the last known ball position, upscale, run the model again.
        The ball is much bigger relative to the crop than to the full frame."""
        if self.last_xy is None:
            return sv.Detections.empty()
        h, w = frame.shape[:2]
        half = int(cfg.ROI_SIZE / 2 * (1 + min(self.missing, 3)))   # widen the search as time passes
        cx, cy = int(self.last_xy[0]), int(self.last_xy[1])
        x1, y1 = max(cx - half, 0), max(cy - half, 0)
        x2, y2 = min(cx + half, w), min(cy + half, h)
        if x2 - x1 < 32 or y2 - y1 < 32:
            return sv.Detections.empty()
        result = self.model(frame[y1:y2, x1:x2], imgsz=cfg.ROI_IMGSZ, conf=cfg.BALL_CONF, verbose=False)[0]
        return self._candidates(result, (x1, y1))

    @staticmethod
    def _tile_origins(length, size, step):
        """Start offsets of overlapping tiles that cover [0, length] including the far edge."""
        if length <= size:
            return [0]
        origins = list(range(0, length - size + 1, step))
        if origins[-1] != length - size:
            origins.append(length - size)
        return origins

    def _sliced_search(self, frame):
        """Run the model on overlapping tiles so the ball gets more pixels."""
        h, w = frame.shape[:2]
        step = max(int(cfg.SLICE_SIZE * (1 - cfg.SLICE_OVERLAP)), 1)
        tiles, offsets = [], []
        for ty in self._tile_origins(h, cfg.SLICE_SIZE, step):
            for tx in self._tile_origins(w, cfg.SLICE_SIZE, step):
                tiles.append(frame[ty:ty + cfg.SLICE_SIZE, tx:tx + cfg.SLICE_SIZE])
                offsets.append((tx, ty))
        found = []
        for result, off in zip(self.model(tiles, imgsz=cfg.SLICE_IMGSZ, conf=cfg.BALL_CONF, verbose=False), offsets):
            det = self._candidates(result, off)
            if len(det) > 0:
                found.append(det)
        return sv.Detections.merge(found) if found else sv.Detections.empty()

    # ------------------------------------------------------------------- one frame
    def find(self, frame, idx, ball_candidates):
        """ball_candidates: this frame's ball detections from the main full-frame pass.
        Returns (ball Detections with 0 or 1 box, which search found it)."""
        found_by = "full frame"
        ball = self._pick(ball_candidates)
        if len(ball) == 0 and cfg.ENABLE_ROI_SEARCH:                      # crop near last position
            ball = self._pick(self._search_near_last(frame))
            found_by = "crop"
        if len(ball) == 0 and cfg.ENABLE_SLICED_SEARCH and idx % cfg.SLICE_EVERY_N == 0:   # tiles
            ball = self._pick(self._sliced_search(frame))
            found_by = "tiles"
        if len(ball) == 0:
            self._register_miss()
        return ball, found_by
