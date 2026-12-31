"""CombinedDetector: people from one model, ball from a ball-only model fed a squashed frame (no weights needed)."""
from types import SimpleNamespace

import numpy as np
import torch

from soccer_active_play.detectors import BALL, PLAYER, CombinedDetector, Det


class FakePeople:
    has_referee = True

    def __init__(self, dets):
        self.dets = dets

    def detect(self, frame):
        return list(self.dets)


class FakeBallModel:
    """Returns fixed boxes in the coordinates of the image it is given, and records that image's shape."""

    def __init__(self, boxes, scores):
        self.boxes, self.scores, self.seen = boxes, scores, None

    def predict(self, img, imgsz, conf, verbose, device):
        self.seen = img.shape
        b = SimpleNamespace(xyxy=torch.tensor(self.boxes, dtype=torch.float32).reshape(-1, 4),
                            conf=torch.tensor(self.scores, dtype=torch.float32),
                            cls=torch.zeros(len(self.scores)))
        return [SimpleNamespace(boxes=b)]


def make(people, boxes, scores, **kw):
    d = CombinedDetector.__new__(CombinedDetector)
    d.people, d.has_referee = FakePeople(people), True
    d.ball_model, d.ball_ids = FakeBallModel(boxes, scores), [0]
    d.ball_imgsz, d.ball_conf, d.squash = 1280, 0.25, kw.get("squash", True)
    d.device, d.keep_people_ball = None, kw.get("keep_people_ball", False)
    return d


def frame():
    f = np.zeros((1080, 1920, 3), np.uint8)
    f[:] = (40, 140, 40)  # grass
    f[500:520, 950:970] = 255  # a white ball at (960, 510)
    return f


def test_squashed_boxes_are_scaled_back():
    # (960, 510) in a 1920x1080 frame is (640, 604.4) in the 1280x1280 squashed image
    d = make([], [[630, 595, 650, 614]], [0.8])
    out = d.detect(frame())
    assert d.ball_model.seen[:2] == (1280, 1280)
    (ball,) = [x for x in out if x.label == BALL]
    cx, cy = (ball.box[0] + ball.box[2]) / 2, (ball.box[1] + ball.box[3]) / 2
    assert abs(cx - 960) < 2 and abs(cy - 510) < 2


def test_people_ball_replaced_and_body_balls_dropped():
    person = Det(np.array([900.0, 300, 1020, 700]), 0.9, PLAYER)  # ball at y=510 is on the upper body
    own = Det(np.array([100.0, 100, 110, 110]), 0.5, BALL)
    d = make([person, own], [[630, 595, 650, 614]], [0.8])
    out = d.detect(frame())
    assert [x.label for x in out] == [PLAYER]
    d2 = make([person, own], [], [], keep_people_ball=True)
    assert [x.label for x in d2.detect(frame())] == [PLAYER, BALL]
