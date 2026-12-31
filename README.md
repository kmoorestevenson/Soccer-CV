# Soccer CV

Computer-vision tools for amateur soccer match video (VEO / Hudl style halfline cameras). All tools use the
bundled YOLO model (`weights.pt`) to find players, goalkeepers, referees and the ball, then build on that:

- **Active Play** (`soccer_active_play/`): highlights every player within an adjustable radius (default 5 yards)
  of the ball, on a panning, zooming camera.
- **Referee View** (`referee_view/`): shows the referee's field of view from their position and body orientation, marks
  what is blocked, and scores how credible a call is from angle of view and proximity.
- **Stoppages** (`stoppage_detection/`): finds referee whistles in the audio and guesses what kind of stoppage each
  one is (foul, injury, ball out, period end, ...), with a labeling and training workflow to improve on the rules.

## Feature progress

| Feature | Status | Where it stands |
|---|---|---|
| Active Play | In progress | Works end to end; scored on a synthetic clip and tested on real VEO footage. The current model (v4, fine-tuned on labeled match frames) finds more real balls and gets the referee right far more often, but the ball is still the weak spot (white boots and socks read as balls). Next: zoom-aware yard scale (Referee View already measures zoom per frame), and training frames from more matches and kit colours. |
| Referee View | In progress | View cone, blocked areas, top-down map and call credibility (angle, proximity by third, line of sight) work on real VEO clips; incidents can be marked by hand at each whistle. Body orientation only (no head turn). The score is a starting point, not fitted to real decisions. Later, once the ball is found reliably: defensive pressure, and stoppages other than whistles. |
| Stoppages | In progress | **Needs a settings change before it works with the current `weights.pt`** (see [Model](#model-weightspt)); finding whistle times is not affected. A stoppage is the referee's whistle for now. Whistle detection finds every clear whistle in the 21 project clips (Foul-42 has none); **the Acme Tornado 635 still needs testing**; rule-based categories work; labeling, cue extraction and a match-grouped baseline trainer are in place. Categories are still rule-based guesses, not a model trained on real matches. |
| Model testing and training images | Working | `test_from_link.py` compares models on a stretch of a shared Hudl link, no account needed (VEO links not yet confirmed on a real one). `extract_frames.py` turns clips into training images; its `--prelabel` boxes get the wrong class names with the current `weights.pt` (see [Model](#model-weightspt)). |

## Repo layout

```
weights.pt              YOLO26m soccer fine-tune, v4 (Git LFS): 0 GoalKeeper, 1 Players, 2 Referee, 3 ball
requirements.txt        dependencies for all tools
soccer_active_play/     Active Play package  (python -m soccer_active_play ...)
referee_view/           Referee View package  (python -m referee_view ...)
tests/                  checks for Referee View and whistle detection (python -m pytest tests)
tools/                  synthetic test clip generator and scorer for Active Play; test_from_link.py + fetch_clip.py (test models on a Hudl/VEO link); extract_frames.py (training images)
stoppage_detection/     Stoppage scripts      (run from inside this folder)
```

## Setup

```bash
git lfs install && git clone https://github.com/kmoorestevenson/Soccer-CV.git   # weights.pt is stored with Git LFS
cd Soccer-CV
pip install -r requirements.txt
```

- Python 3. `numpy<2` and `supervision<0.31` are pinned on purpose (the stoppage tool uses `sv.ByteTrack`).
- **ffmpeg** on your `PATH`: required for whistle detection, optional for Active Play (H.264 output).
- `onnxruntime` is only needed to run Active Play with an `.onnx` export; `scikit-learn` only for `train_baseline.py`.
- A GPU helps a lot. On CPU, Active Play analysis runs at roughly 1.5-2 s per frame.

## Model (`weights.pt`)

Ultralytics **YOLO26m**, fine-tuned for soccer (v4, December 2026): classes `0 GoalKeeper, 1 Players, 2 Referee, 3 ball`,
trained at imgsz 1280 with ultralytics 8.4.55 (AGPL-3.0). It is an end-to-end (NMS-free) model, so ONNX exports have output `[1, 300, 6]`;
both that and the classic `[1, 4+nc, N]` layout are handled by Active Play.

**The class order changed with v4** (it was `0 ball, 1 goalkeeper, 2 player, 3 referee`). Active Play and Referee View read
the class names from the model, so they are fine. Two places still assume the old order:

- **Stoppages**: `stoppage_detection/config.py` has `PERSON_IDS = [1, 2, 3]` and `BALL_IDS = [0]`, so goalkeepers are taken
  for the ball and balls for people. Set `PERSON_IDS = [0, 1, 2]` and `BALL_IDS = [3]` to use v4.
- **`tools/extract_frames.py --prelabel`**: writes v4's class numbers next to the old class names in `data.yaml`. Change the
  names there to `0 GoalKeeper, 1 Players, 2 Referee, 3 ball` before importing the labels.

### Making training images from your own clips

`tools/extract_frames.py` samples frames from match clips (default every 0.5 s, near-identical frames skipped) into a
YOLO dataset with `data.yaml`. The last 20% of each clip goes to `val`, so near-duplicate neighbours never straddle the
split. `--prelabel weights.pt` also writes the current model's boxes as YOLO labels, to import into a labeling tool
(CVAT, Label Studio, Roboflow) and correct rather than draw from scratch. They are guesses: the ball is often missed and
some players come out as referees.

```bash
python tools/extract_frames.py clip-2.mp4 clip-3.mp4 clip-5.mp4 --out frames/ --prelabel weights.pt
# correct the boxes, export YOLO format again, then:
yolo detect train model=weights.pt data=frames/data.yaml imgsz=1280
```

---

## Active Play

Loads a match video, detects and tracks players, referee and ball, and highlights **Active Play** players:
anyone within an adjustable radius (default **5 yards**) of the ball. Built for fixed-position, panning
halfline cameras (VEO / Hudl).

### Usage

```bash
# 1. detect + track once (slow part). Weights can be a native .pt (needs `pip install -U ultralytics`)
#    or an .onnx export. Class names (ball/goalkeeper/player/referee) are read from the model itself.
python -m soccer_active_play analyze match.mp4 --weights weights.pt -o match.analysis.json.gz
#    optionally force CPU with --device cpu; use --device 0 only when CUDA is available
#    optional: export once for CPU/onnxruntime use, then pass the .onnx instead
python -m soccer_active_play export weights.pt --imgsz 1280
#    tune: --imgsz 640|960|1280 (model trained at 1280), --ball-conf 0.10, --player-conf 0.35,
#          --ball-fallback-imgsz 640 (second ball-only pass when the first finds none; 0 = off),
#          --ball-tiles (extra native-res tile pass; slow, added little on real VEO footage)
#    separate ball-only model: --ball-weights ball.pt takes the ball from that model and players,
#          goalkeepers and referees from --weights (see "Two models" below). Works for Referee View too.
#    no weights yet (clean footage / testing only):  --detector color

# 2. render at any radius (fast - no re-detection)
python -m soccer_active_play render match.mp4 match.analysis.json.gz --radius 5  -o active_5yd.mp4 --csv active_5yd.csv
python -m soccer_active_play render match.mp4 match.analysis.json.gz --radius 10 -o active_10yd.mp4

# add --timeline to draw a playback progress bar along the bottom of the rendered video
# (analyze/render always show a console progress bar with fps + ETA)

# 3. interactive viewer with a radius slider (needs a display): space=pause, r=restart, q=quit
python -m soccer_active_play preview match.mp4 match.analysis.json.gz

# or all at once
python -m soccer_active_play run match.mp4 --weights weights.pt --radius 5
```

Run from the repo root. Needs opencv-python, numpy, scipy, and ultralytics (for `.pt`) or onnxruntime (for `.onnx`); ffmpeg is optional (H.264 output).

### Two models: ball from a ball-only model

`--ball-weights` (Active Play `analyze`/`run`, Referee View `analyze`/`run`, `tools/test_from_link.py`) runs a
second, ball-only model on every frame. Its balls replace the main model's; people still come from `--weights`.

```bash
python -m soccer_active_play run match.mp4 --weights weights.pt --ball-weights ball.pt -o match_active.mp4
python -m referee_view run match.mp4 --weights weights.pt --ball-weights ball.pt -o match_view.mp4
python tools/test_from_link.py "<link>" --start 34:00 --duration 20 --weights weights.pt --ball-weights ball.pt
```

- The ball-only model from Roboflow was trained on images **stretched** to a square, so the frame is squashed to
  `--ball-imgsz` (default 1280) x 1280 before it goes in, and the boxes are scaled back. `--no-ball-squash`
  letterboxes instead (much worse for that model on VEO footage).
- `--ball-model-conf` (default 0.25): that model's hits are nearly all real at 0.25.
- The main model's own ball passes are switched off, unless `--keep-people-ball` asks to use its ball when the
  ball-only model finds none.
- Cost: one more full-frame pass, about +0.6 s/frame on 4 CPU cores.

### How it handles the panning camera

| Problem | Approach (file) |
|---|---|
| Whole image moves as the camera pans/zooms | Background optical flow (people masked) -> similarity transform per frame (`camera.py`) |
| Tracks must survive the pan | Track predictions are warped by that transform before matching (`tracking.py`) |
| Trails must stick to the grass | Trails stored in frame-0 pitch coordinates, re-projected each frame (`pipeline.py`) |
| "5 yards" changes with depth/zoom | Pixel->yard scale calibrated every frame from player heights (`ground.py`) |
| Ball is tiny, or huge in zoomed-in shots | Second ball-only pass at 640 when the 1280 pass finds none (optional `--ball-tiles`) (`detectors.py`) |
| False balls (shorts logos, line markings) | Ball boxes on a player's upper 65% or with plain grass in the middle are dropped (`detectors.py`) |
| Ball briefly lost / one-off false detections | Ball track needs 3 matching detections (or one >= 0.6 conf) before it is trusted; coasts up to 8 frames; a newly confirmed ball replaces a coasting one; centre-of-frame prior (`tracking.py`) |
| Active list flickering at the radius edge | Hysteresis: leave at radius x 1.15, minimum 4 active frames (`active_play.py`) |

### Active Play definition

Distance = ground-plane distance (yards) between the player's **feet** (bottom-centre of box) and the ball.
Referees are excluded unless `--include-referee`. The ball may be a coasting prediction for up to
`max_ball_gap` (8) frames; beyond that nobody is active and the HUD says "no ball".

### Known limits (read before trusting numbers)

* **Player height assumption** (`--player-height-m`, default 1.78). This sets the yard scale. Youth teams need a
  smaller value (U12 ~1.45) or 5 "yards" will be too small.
* **`--hfov`** (default 70 deg) only affects the depth axis scale; set it to your camera's output FOV if known.
* **Airborne ball**: the ball's pixel position is treated as on the ground, so a high ball reads as farther away.
* Calibration is a flat-pitch pinhole approximation. Accuracy on the synthetic test: median 0.5 yd error with
  clean detections. A line-based pitch homography would be the next step for tighter numbers.
* With a model that has referee/goalkeeper classes (the supplied `weights.pt`), roles come from the detector (voted per
  track, so one-frame label flicker is ignored) and jersey colour is only used to split outfield players into two teams.
  Without them (`--detector color`) the referee is guessed from colour, which is unreliable.
* The `color` detector is a test baseline, not for real matches.

### Verification (synthetic 450-frame halfline-pan clip with exact ground truth)

`tools/make_synthetic.py` renders a pinhole camera panning ~35 deg after the ball; `tools/check_synthetic.py`
scores the result; `tools/oracle_run.py` feeds noisy ground-truth boxes (stand-in for a good detector).

| | colour baseline | noisy-GT detector |
|---|---|---|
| Pan estimate vs true yaw (correlation) | 0.996 | 0.996 |
| Ball on track | 93% of frames | 100% |
| Distance error, median / p90 | 0.8 / 4.7 yd | 0.5 / 1.4 yd |
| Active-set precision / recall @ 5 yd | 0.94 / 0.97 | 0.96 / 0.95 |
| Track IDs per player (1 = ideal) | 2.7 | 1.3 |
| Team split purity | 95% | 95% |
| Goalkeeper / referee roles | n/a | 100% (with 15% GK label flicker) |

These are synthetic results: they show the geometry and logic work, **not** how a detector performs on real
VEO/HUDL footage. See below for real-footage results.

### Real-footage status

Goalkeepers count as players for Active Play.

Ball results with the current model (v4), estimated by checking samples of its detections by eye:

| Clip | Frames where the real ball is found | Ball detections that are right |
|---|---|---|
| Foul-24 | ~39% | ~70% |
| Foul-44 | ~64% | ~95% |
| clip-2, first 30 s (probably in the training data) | ~50% | ~80% |

On these three clips the referee and goalkeeper boxes were right in most samples. On a Hudl match the model had never seen it
was weaker: the referee was right in 7 of 12 and 11 of 12 samples in two stretches, and in none of 12 in a third with other
teams, where outfield players in yellow were labeled goalkeepers. White boots and socks are still the most common false ball.

The yard scale along the depth axis is off at the default `--hfov 70` (about 42 fits the VEO view of clip-2) and drifts with
zoom. Referee View measures the zoom per frame; Active Play does not use that yet.

### Testing a model on a Hudl or VEO link

`tools/test_from_link.py` takes the shared link you get to watch a game (Hudl or VEO, no account needed), downloads
only the stretch you ask for, runs Active Play with one or more weights files, renders the highlighted video for each
and prints a comparison table (ball found %, players, referees and goalkeepers per frame, speed). Use a game that has
no frames in the training data, so the numbers show how the model does on new footage.

```bash
python tools/test_from_link.py "https://fan.hudl.com/...schedule?...&s=<id>&shared=true" --start 25:40 --duration 60 \
    --weights weights.pt new_weights.pt
# results: link_tests/<game-id>/summary.csv plus <weights>.active.mp4 per model

# just the clip, no test
python tools/fetch_clip.py "<hudl or veo link>" --start 25:40 --duration 60 -o clip.mp4
```

Hudl: schedule share links and vCloud embed links of free broadcasts; only the ~4 s stream pieces that
cover the stretch are downloaded. VEO: shared match links through yt-dlp (`pip install -U yt-dlp`). ffmpeg must be on PATH.

---

## Referee View

Finds the referee and the assistants, reads which way their bodies face, and shows what each could and could not see.

```bash
# 1. once per clip (slow). The body-pose model (yolo26m-pose.pt) is downloaded on first use
python -m referee_view analyze match.mp4 --weights weights.pt -o match.refview.json.gz
#    already ran Active Play on this video? add  --players-from match.analysis.json.gz  to skip finding the players again

# 2. click where each incident happened (optional, needs a screen). Saved to match.marks.csv
python -m referee_view mark match.mp4 match.refview.json.gz

# 3. video with the view cone and a side panel: top-down map, ball status, call card at each call
python -m referee_view render match.mp4 match.refview.json.gz -o match.refview.mp4 --csv view.csv

# 4. credibility of calls: calls.csv plus a still of each
python -m referee_view calls match.mp4 match.refview.json.gz                      # your marks, plus whistles you have not looked at
python -m referee_view calls match.mp4 match.refview.json.gz --at 12.4            # incident at 12.4 s, at the ball
python -m referee_view calls match.mp4 match.refview.json.gz --at 12.4 --spot 910 455   # ... or at this pixel
```

Each official has one colour everywhere: referee blue, assistant 1 orange, assistant 2 purple. A light wash is ground they
can see, dark ground with stripes is hidden from them behind somebody, and grey on the map is off camera, so nobody knows
who stood there. Call credibility is about the referee; `view.csv` lists what each official could see of every player. `--fov` (default 120 degrees) and `--range` (default 40 yards) set the cone.

### Marking the incident

A call can be for something off the ball, or away from where the ball ends up. `mark` opens the video just before every
stoppage, which for now means every whistle heard in the audio. Step to the moment (`a` / `d` one frame, `j` / `l` half a second, space plays) and click the
ground where it happened; click again to move the mark. Enter goes to the next one, `b` back, `x` means no call here, `q`
quits. Every click is saved, and the next run starts at the first one you have not done. `--at 12.4` adds a stop at a
moment the tool did not find.

`calls` and `render` pick up `<video>.marks.csv` by themselves (or `--marks FILE`). A whistle you have not looked at is
scored at the ball, and the card says "assumed at the ball".

### Credibility of a call

`credibility = angle^0.6 x proximity^0.4 x line of sight`, 0 to 100. Angle is the biggest part. The parts multiply, so
being close does not make up for looking the wrong way.

| Part | How it is scored |
|---|---|
| Angle of view | 100 within 15 degrees of the centre of view, 0 at the edge of the cone |
| Proximity | How close the referee was against how close they should be, which depends on the third (below) |
| Line of sight | x1 with a clear view, down to x0.3 when the incident was completely hidden |

| Ball is in the | Proximity 100 within | Proximity 0 from |
|---|---|---|
| attacking third | 18 yd | 40 yd |
| middle third | 22 yd | 50 yd |
| defensive third | 26 yd | 60 yd |

Thirds are seen from the team on the ball. Defensive pressure is not part of the score for now: it needs a more reliable
ball detection.

Angle, distance and line of sight are medians over the second around the incident. Without a mark, a whistle's
incident is taken as 1 second before it (`--whistle-lag`). What the tool cannot read is said in the output, and you can fill it in:
`--attack left|right` (way the team on the ball attacks, as seen in the video), `--third attacking|middle|defensive`, and
`--pitch-length` (default 110 yd).

The score says how good the view was, not whether the call was right. All numbers are in `credibility.py` and are a
starting point. In a small study of 42 penalty situations in the Norwegian top league, decisions were correct in 83% of
cases within 10 m, 64% at 10-20 m and 50% beyond 20 m, and in 86% with a clear sight of the incident against 27% with a
poor one ([Johansen & Erikstad 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7820113)).

### How it works

| Step | Approach (file) |
|---|---|
| Who is who | Referee boxes linked into paths; the one nearest the middle of the players is the referee, up to two others in the same kit are assistants (`pipeline.py`) |
| Body orientation | Pose model on the referee: signed shoulder width gives towards / away; nose, knees and running direction give the side; smoothed over about 0.3 s (`orientation.py`) |
| Yards and angles while zooming | Focal length measured from how the background shifts as the camera turns; one ground scale for the whole clip, corrected for the camera looking down (`calibration.py`) |
| Thirds | The halfway line is the white line running straight away from the camera with the centre circle on it; the measured pan carries it to every frame (`field.py`) |
| Which way the attack goes | The team clearly nearest the ball attacks away from the goal it defends (the side its players stand on). In a duel, the way the ball travelled over the last 3 seconds decides (`field.py`) |
| Stoppages | Every whistle found in the audio (`stoppage_detection/whistle_timestamps.py`) |
| Blocked areas | Every other person hides the ground behind them, as an upright cylinder (`visibility.py`) |

### Known limits

* **Body, not eyes**: a referee looking over their shoulder is shown as looking where the chest points.
* Without a mark the incident defaults to the ball. An airborne ball reads as further away; a ball far from everybody is ignored. When
  the ball was missed, use `mark` or `--spot`.
* An assistant in a different kit colour from the referee is left out. Assistants on the camera's own touchline are rarely
  in the picture.
* People off camera or missed by the detector cast no shadow.
* Thirds need the halfway line and part of the centre circle in the clip at least once, and a camera by the halfway line.
  Without them the call is scored as the middle third and says so.
* The way of the attack can be read wrongly, for instance after a long ball backwards. Check the card, use `--attack`.
* The whistle finder misses some whistles and can pick up other sounds; use `--at` for a known moment.
* If the camera never turns, zoom cannot be measured and `--hfov` (default 70) is used.
* `--player-height-m` sets the yard scale, as in Active Play.

---

## Stoppages

Detects the stoppages a referee whistles in a soccer match (fouls, injuries, ball out of play, period end, and so on).

**How it works in one sentence:** the audio is scanned for referee whistles; each whistle marks a stoppage, and the video from just before and after it (players on the ground, contact between opposing players, where the ball went) is used to guess *what kind* of stoppage it was.

All scripts live in `stoppage_detection/` and import each other by name, so **run them from inside that folder** (`cd stoppage_detection`).

The tool has two parts:

1. **The analyzer** (`main.py`): runs on a match video, detects players, referee and ball, finds whistles, and classifies each stoppage with a transparent rule-based guess. It can write an annotated video and a CSV.
2. **The learning toolkit** (`label_clips.py` -> `extract_cues.py` -> `train_baseline.py`): lets you label real clips, turn them into a table of numbers, and check fairly whether a trained model beats the current rules.

> The categories are a **rule-based guess**, not a model trained on real matches. Every answer comes with its evidence so you can judge it, and the CSV has a blank `manual_category` column for corrections.

### Requirements

Install the repo requirements (see [Setup](#setup)), plus:

- **ffmpeg** on your `PATH` (needed for whistle detection and for restoring audio).
- `scikit-learn` is only needed for `train_baseline.py`.
- `label_clips.py` needs a screen and regular `opencv-python` (not `opencv-python-headless`).
- All `.py` files must stay in the same folder. Settings live in `config.py`.
- The bundled `weights.pt` at the repo root is used by default; use `--weights` for a different model.

### Quick start

```bash
cd stoppage_detection

# Annotated video with whistles and categorized stoppages, original audio kept
python main.py match.mp4 match_annotated.mp4 --detect-whistles --keep-audio

# Just list the whistles and stoppages (no video written)
python main.py match.mp4 --stoppages-only

# Same, with a different model and a ball-detection report
python main.py match.mp4 out.mp4 --weights path/to/other.pt --detect-whistles --ball-report report/

# Whistle timestamps only (audio only, no video analysis)
python whistle_timestamps.py match.mp4 --csv whistles.csv --srt whistles.srt
```

At startup, `main.py` asks (in a terminal) for the referee and team jersey colors. Press Enter to skip any of them; the colors are then learned automatically.

#### `main.py` options

| Option | Meaning |
|---|---|
| `source`, `target` | Input video and annotated output video |
| `--weights` | YOLO weights file (default: repo-root `weights.pt`) |
| `--detect-whistles` | Find whistles in the audio, categorize each stoppage, show a banner on the video |
| `--whistle-csv` | Where to save the stoppages (default `stoppages.csv`) |
| `--stoppages-only` | Report whistles and stoppages only; no output video. Implies `--detect-whistles` |
| `--keep-audio` | Copy the original audio into the output (it is silent otherwise) |
| `--ball-report DIR` | Save ball coverage numbers, gap tables and frames worth labeling |

### How the analyzer works

```
audio  ->  whistle_timestamps  ->  whistles (start, end, pitch, loudness)
                                         |
video  ->  YOLO people + ball  ->  ByteTrack ids  ->  ball search + gap bridging
       ->  roles / teams       ->  per-frame cues  ->  stoppage classification
                                                  ->  banner on video + stoppages.csv
```

#### 1. Whistle detection (`whistle_timestamps.py`)
Extracts the audio with ffmpeg and looks for the sound of a pealess referee whistle (Fox 40 type): **two steady tones side by side**, typically around 3600 and 4000 Hz. A sound counts as a whistle only if:

- **two tones hold their pitch** together for at least 0.22 s, both between 2500 and 4400 Hz and 200-800 Hz apart,
- **both stand out** from the frequencies around them. Loudness does not matter, so distant whistles count; when there is shouting at the same moment they have to stand out more,
- **nothing continues the pattern below them**: a voice is a ladder of evenly spaced harmonics, a whistle is not.

| Audio (whistles marked by eye on spectrograms) | Before | Now |
|---|---|---|
| 21 project clips, 22 whistles, one of them in three clips (used for tuning) | 4 found, 32 false alarms | 22 found, 1 false alarm |
| 15 min of a Hudl match, 22 whistles (not used for tuning) | 13 found, 85 false alarms | 16 found, 1 false alarm |

The misses are very short chirps and faint, distant whistles; `--min-strength 9` finds a few more of them at the cost of more false alarms. It cannot tell the match referee's whistle from one on the next field. A pea whistle has a single tone and is not found by default: `--single-tone` runs the original detector for those.

Whistles referees normally use, against that 2500-4400 Hz band:

| Whistle | Pitch | Covered |
|---|---|---|
| Molten Valkeen, Molten Dolfin F | [3670 + 4150 Hz](https://shop.moltensports.jp/products/ra0030-k) (maker's figure for the Valkeen; [retailer's](https://allzweck.de/en/products/molten-dolfin-f-referee-whistle) for the Dolfin F) | Yes |
| Fox 40 Classic, Fox 40 Fuziun CMG | No reliable published tones | Unconfirmed: needs a recording |
| Acme Tornado 635 | One retailer says [1900-3200 Hz](https://www.kiam-harmony.net/tornado-no-635-schiedsrichterpfeife.html) | **Still needs testing** on a recording: may be too low |

`--fmin 1900` covers the whole Tornado range, but on 45 minutes of match audio it added 12 false alarms.

#### 2. Detection and tracking (`pipeline.py`)
For each frame, one YOLO pass finds people and ball candidates. People are tracked with ByteTrack. The pipeline also records the per-frame cues used for classification: players lying on the ground, opposing players in contact, whether the referee is on screen, and the ball position.

#### 3. Finding the ball (`ball_finder.py`, `ball_track.py`)
The ball is small and scores low, so there are layers of fallbacks:

1. Pick the candidate closest to the last known position (or the most confident one after a big jump).
2. If none, re-run the model on an upscaled crop around the last position.
3. If still none, every Nth frame, run the model on overlapping tiles of the whole frame.

`BallTrack` then carries the ball through short gaps with a constant-velocity-plus-friction guess (drawn as a dashed marker, **never counted as a detection**), and notes whether the ball was heading out of the frame when it vanished. `SuspectSaver` stores frames worth labeling (long misses, low-confidence detections on a player's feet).

#### 4. Roles and teams (`roles.py`, `colors.py`)
Identifies the referee (your assigned jersey color, the model's "referee" class, or automatic color clustering) and learns two team colors. Teams are used only to tell whether *opposing* players are in contact.

#### 5. Stoppage classification (`stoppage.py`, `stoppage_tracker.py`)
Each whistle is classified once enough video after it has been seen. Rules are checked in this order, and the first match wins:

| Category | Triggered by |
|---|---|
| **Period end** | 3 or more whistles in quick succession (a triple blast) |
| **Foul or injury (player down)** | A player lying on the ground (box wider than tall) around the whistle |
| **Foul (contact)** | Opposing players overlapping just before the whistle |
| **Ball out of play (likely)** | Ball seen heading out of the frame and gone, or not visible before the whistle |
| **No-contact stoppage (offside or other)** | None of the above |
| **Unknown** | No video around the whistle |

Each result has a confidence (`low` / `medium` / `high`) and a plain-language evidence string.

**Known limits:**
- Offside cannot be confirmed: it needs pitch lines, which are not detected.
- "Ball out of play" is only trusted when the ball is normally detected in the video (at least 25% of frames).
- Ball-exit detection assumes a **fixed camera**. On a panning broadcast view, the ball may leave the frame because the camera moved.
- `PIXELS_PER_METER` is a rough constant; speeds and distances are only approximate unless you calibrate it.
- A video with no audio track, or with ffmpeg missing, skips whistle detection (with a message).

### Outputs

- **Annotated video**: players in their jersey colors, referee highlighted, ball highlighted (dashed marker when predicted), and a red `WHISTLE #n - STOPPAGE` banner with the category.
- **`stoppages.csv`**: one row per whistle: time, duration, pitch, loudness, `category`, `confidence`, `evidence`, `referee_on_screen_pct`, and an empty `manual_category` column.
- **Ball report** (with `--ball-report DIR`): `ball_frames.csv`, `ball_gaps.csv`, `ball_windows.csv`, `ball_summary.txt`, plus raw frames and `saved_frames.csv` for labeling.

### Training a model from your own labeled clips

The rules are a starting point. To find out whether a learned model does better, use this workflow.

#### Step 1: Label clips
Put clips in a folder, **one sub-folder per match** (e.g. `clips/match_a/foul_1.mp4`). Then:

```bash
cd stoppage_detection
python label_clips.py clips/
```

Each clip loops; press a key to label it. Labels are saved to `clips/labels.csv` on every key press, so you can quit and resume.

| Key | Label | | Key | Action |
|---|---|---|---|---|
| 1 | foul | | u | undo |
| 2 | offside | | s | skip |
| 3 | injury_no_foul | | space | pause / resume |
| 4 | period_end | | `[` `]` | slower / faster |
| 5 | other_stoppage | | r | restart clip |
| 6 | not_a_stoppage | | q | save and quit |

Decide your labeling rules once and keep them (for example, whether handball counts as a foul). The label set is in `config.py`.

#### Step 2: Extract cues

```bash
python extract_cues.py clips/
```

Runs the detector on every labeled clip, finds the whistle in its audio, and writes `clips/cues.csv` with one row per clip. Useful options: `--fast` (skip the slow tiled ball search), `--fallback-anchor SECONDS` (measure clips with no detectable whistle around a fixed time), `--redo` (recompute finished clips). The run can be stopped and restarted; clips already in the table are skipped.

The features (`cue_features.py`) are measured relative to the moment the whistle starts and cover:

- players on the ground and in contact,
- the ball (seen, exited the frame, speed, how far it moved afterward),
- whether play freezes after the whistle (player speed before vs. after),
- the referee (on screen, distance to the ball),
- the whistle itself (duration, pitch, loudness, burst size).

Where the whistle sits in the clip, and the clip's length or resolution, are deliberately **not** used, since they describe how the clip was cut rather than what happened.

#### Step 3: Train and evaluate a baseline

```bash
python train_baseline.py clips/cues.csv                      # foul vs. offside
python train_baseline.py clips/cues.csv --positive offside   # the other way round
```

Compares four approaches on identical splits: always guessing the most common label, the current rules, logistic regression, and boosted trees. Whole matches are held out together (leave-one-match-out, or 5 grouped folds with many matches), and the 95% interval resamples whole matches, so it is wide when there are few matches. That is the honest answer. Results go to `clips/baseline/`:

- `results.csv`: balanced accuracy, F1, AUC and interval per model,
- `folds.csv`: the split of every clip (give the **same** folds to any later model so it is judged on the same held-out matches),
- `predictions.csv`: out-of-fold probabilities per clip.

### File reference

| File | Purpose |
|---|---|
| `main.py` | Command-line entry point for the analyzer |
| `pipeline.py` | Per-frame work: detect, track, draw, collect cues |
| `ball_finder.py` | Ball search: full frame, crop, tiled fallback |
| `ball_track.py` | Gap bridging, exit-from-frame check, coverage report, suspect-frame saver |
| `roles.py` | Referee / goalkeeper / team identification |
| `colors.py` | Jersey color sampling, naming and the startup color prompt |
| `drawing.py` | Highlights and labels drawn on the video |
| `metrics.py` | Speed and distance helpers (metres, rough scale) |
| `whistle_timestamps.py` | Audio extraction and whistle detection (also runs standalone) |
| `stoppage_tracker.py` | Ties whistles to frames, classifies them, draws the banner, writes the CSV |
| `stoppage.py` | The rule-based stoppage classifier |
| `audio_mux.py` | Copies the original audio back into the annotated video |
| `label_clips.py` | Key-press clip labeling tool |
| `extract_cues.py` | Turns labeled clips into a feature table |
| `cue_features.py` | The feature definitions (one row per whistle) |
| `train_baseline.py` | Match-grouped evaluation of simple models vs. the rules |
| `config.py` | All tunable settings |

### Configuration (`config.py`)

Things you will most likely need to change:

- `PERSON_IDS`, `BALL_IDS`: class ids in **your** model (defaults: people `[1, 2, 3]`, ball `[0]`; the current `weights.pt` needs `[0, 1, 2]` and `[3]`).
- `DETECT_IMGSZ`: full-frame inference size (default 1280).
- `PERSON_CONF`, `BALL_CONF`: detection thresholds (the ball one is deliberately low).
- `PIXELS_PER_METER`: calibrate for real speed and distance units.
- `ENABLE_ROI_SEARCH`, `ENABLE_SLICED_SEARCH`, `SLICE_EVERY_N`: trade accuracy against speed in ball search.
- `LABELS`: the clip labeling scheme.

Classification thresholds (look-back/look-ahead windows, fallen-player ratio, burst size, etc.) are at the top of `stoppage.py`; ball-bridging limits are at the top of `ball_track.py`.
