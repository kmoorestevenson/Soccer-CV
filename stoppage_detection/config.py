"""
Settings you may want to tune. Every other module reads them from here.
"""
from pathlib import Path

# ------------------------------------------------------------------ the model
WEIGHTS = str(Path(__file__).resolve().parent.parent / "weights.pt")  # bundled fine-tune at the repo root
PERSON_IDS = None             # class ids for people; None = read from the model's class names (model_classes.py)
BALL_IDS = None               # class ids for the ball; None = same. Set a list, e.g. [3], only for unusual names
DETECT_IMGSZ = 1280           # inference size for the full frame (same as the bundled weights were trained at)

# detection thresholds (the model runs at the lower of the two, then each class is filtered)
PERSON_CONF = 0.25            # min confidence for people
BALL_CONF = 0.08              # min confidence for ball candidates (low: the ball scores low)

# ---------------------------------------------------------------- metrics / colors
PIXELS_PER_METER = 10.0       # ROUGH: only meaningful for a fixed camera; calibrate for real units
WINDOW = 5                    # frames used to estimate speed
COLOR_EMA = 0.2               # how fast an object's color estimate adapts (0-1)
ROLE_VOTES = 30               # frames of history for the referee/player vote and the team vote
COLOR_MATCH_MAX = 70          # max Lab distance for a jersey to count as matching an assigned color

# ------------------------------------------------------------------- highlights
BALL_RADIUS_PX = 150          # "near the ball" radius, in pixels (the near-ball feature is switched off)
INCLUDE_REFEREE_NEAR = False  # count the referee in the nearby-players total?
HIGHLIGHT_BGR = (255, 0, 255)        # color used to highlight players inside the radius (BGR)
REF_HIGHLIGHT_BGR = (0, 255, 255)    # constant referee highlight (yellow, BGR)
BALL_HIGHLIGHT_BGR = (255, 255, 0)   # constant ball highlight (cyan, BGR)
SHOW_PREDICTED_BGR = (0, 200, 255)   # color of the "predicted" ball marker (BGR)

# ------------------------------------------------------------ ball candidate selection
MAX_JUMP_PX = 200             # max plausible ball movement per frame (grows while the ball is missing)
BALL_TRUST_CONF = 0.40        # a candidate at least this confident is accepted even after a big jump
BALL_FORGET_FRAMES = 30       # forget the last ball position after this many frames without a ball

# fallback searches, tried in this order when the normal full-frame pass finds no ball
ENABLE_ROI_SEARCH = True      # re-run the model on an upscaled crop around the last ball position
ROI_SIZE = 384                # crop width/height in px (grows while the ball stays missing)
ROI_IMGSZ = 640               # size the crop is upscaled to for inference
ENABLE_SLICED_SEARCH = True   # run the model on overlapping tiles (slower, finds tiny balls)
SLICE_SIZE = 640              # tile width/height in px
SLICE_OVERLAP = 0.25          # fraction of overlap between neighboring tiles
SLICE_IMGSZ = 640             # inference size per tile (raise, e.g. 960, to magnify the ball more)
SLICE_EVERY_N = 3             # only run the sliced search on every Nth frame (it is expensive)

# bridging gaps: when the detector loses the ball, a constant-velocity guess carries it for a few frames
# (ball_track.py has BRIDGE_MAX_FRAMES, EXIT_* and the other limits)
BRIDGE_BALL = True            # draw the predicted ball and make the search crop follow it

# ----------------------------------------------------------------------- whistles
WHISTLE_SR = 16000            # audio sample rate used to look for whistles
WHISTLE_BANNER_S = 4.0        # how long the STOPPAGE banner stays up after a whistle starts

# ------------------------------------------------- labels (label_clips.py)
# What you can label a clip as: key pressed -> label written to labels.csv.
# Decide your rules ONCE and keep them (e.g. does handball count as a foul?). Suggested:
#   foul            any foul or handball the referee whistles for, with or without a card or an injury
#   offside         whistle for offside
#   injury_no_foul  play stopped for an injury and no foul was committed
#   period_end      half time or full time (triple blast)
#   other_stoppage  any other whistled stoppage (kick-off, substitution, ball out of play, ...)
#   not_a_stoppage  the whistle was a fan / bench / another match, play carried on
LABELS = {"1": "foul", "2": "offside", "3": "injury_no_foul", "4": "period_end",
          "5": "other_stoppage", "6": "not_a_stoppage"}

# --------------------------------------------------------- jersey colors you can type in
NAMED_COLORS = {  # BGR
    "red": (40, 40, 220), "maroon": (0, 0, 128), "orange": (0, 140, 255),
    "yellow": (0, 230, 255), "green": (60, 180, 60), "cyan": (255, 220, 0),
    "sky": (235, 206, 135), "blue": (220, 90, 20), "navy": (128, 0, 0),
    "purple": (180, 50, 130), "pink": (200, 120, 255), "brown": (40, 70, 120),
    "white": (245, 245, 245), "gray": (128, 128, 128), "grey": (128, 128, 128),
    "black": (25, 25, 25),
}
