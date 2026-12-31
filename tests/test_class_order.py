"""Class ids come from the model's own names, whatever their order:  python -m pytest tests"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "stoppage_detection"), str(ROOT)]
import config as cfg  # noqa: E402
import model_classes  # noqa: E402
from tools.extract_frames import yolo_lines  # noqa: E402

V4 = {0: "GoalKeeper", 1: "Players", 2: "Referee", 3: "ball"}
ORIGINAL = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}


@pytest.mark.parametrize("names, people, ball", [
    (V4, [0, 1, 2], [3]), (ORIGINAL, [1, 2, 3], [0]), ({0: "person", 32: "sports ball"}, [0], [32])])
def test_ids_follow_the_names(names, people, ball):
    model = SimpleNamespace(names=names)
    assert model_classes.person_ids(model) == people
    assert model_classes.ball_ids(model) == ball


def test_config_overrides_the_names(monkeypatch):
    monkeypatch.setattr(cfg, "BALL_IDS", [7])
    assert model_classes.ball_ids(SimpleNamespace(names=V4)) == [7]


def test_unknown_names_are_an_error():
    with pytest.raises(ValueError, match="BALL_IDS"):
        model_classes.ball_ids(SimpleNamespace(names={0: "a", 1: "b"}))


@pytest.mark.parametrize("names, ball", [(V4, 3), (ORIGINAL, 0)])
def test_prelabels_use_the_low_threshold_for_the_ball_only(names, ball):
    """Every class at confidence 0.2: only the ball passes (0.15), the people do not (0.30)."""
    boxes = SimpleNamespace(cls=np.arange(4), conf=np.full(4, 0.2), xywhn=np.full((4, 4), 0.5))
    lines, counts = yolo_lines(SimpleNamespace(boxes=boxes), [names[i] for i in range(4)], 0.30, 0.15)
    assert [int(line.split()[0]) for line in lines] == [ball]
    assert counts == [int(i == ball) for i in range(4)]
