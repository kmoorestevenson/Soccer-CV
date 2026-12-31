"""
Which of the model's class ids are people and which are the ball, read from the class names stored in
the weights file. The order of the classes differs between training runs, so ids are never assumed.
PERSON_IDS / BALL_IDS in config.py override this for a model with unusual names.
"""
import config as cfg

PERSON_WORDS = ("player", "keeper", "goalie", "referee", "person", "official")


def person_ids(model):
    return _ids(model, cfg.PERSON_IDS, "PERSON_IDS", lambda n: any(w in n for w in PERSON_WORDS))


def ball_ids(model):
    return _ids(model, cfg.BALL_IDS, "BALL_IDS",
                lambda n: "ball" in n and not any(w in n for w in PERSON_WORDS))


def _ids(model, override, setting, matches):
    if override is not None:
        return list(override)
    ids = [int(i) for i, n in model.names.items() if matches(str(n).lower())]
    if not ids:
        raise ValueError(f"cannot tell from the model's class names {model.names}: set {setting} in config.py")
    return ids
