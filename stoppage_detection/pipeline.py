"""
The per-frame work: detect people and the ball, follow the ball over time, draw the overlay,
and hand the cues to the stoppage tracker.

  detect people (YOLO) -> ByteTrack ids -> find the ball (ball_finder) -> bridge gaps (ball_track)
  -> role/team per person (roles) -> draw -> stoppage cues (stoppage_tracker)
"""
from collections import defaultdict, deque

import numpy as np
import supervision as sv

import ball_track
import colors
import config as cfg
import drawing
import metrics
import model_classes
import stoppage


class MatchAnalyzer:
    def __init__(self, model, fps, roles, ball_finder, stoppages=None, suspect_saver=None):
        self.model = model
        self.person_ids = model_classes.person_ids(model)
        self.ball_ids = model_classes.ball_ids(model)
        self.fps = fps
        self.roles = roles                    # roles.RoleClassifier
        self.finder = ball_finder             # ball_finder.BallFinder
        self.stoppages = stoppages            # stoppage_tracker.StoppageTracker or None
        self.suspect_saver = suspect_saver    # ball_track.SuspectSaver or None

        self.tracker = sv.ByteTrack()
        self.history = defaultdict(lambda: deque(maxlen=cfg.WINDOW + 1))   # tracker_id -> recent positions (m)
        self.distance = defaultdict(float)                                 # tracker_id -> metres covered
        self.color_state = {}                                              # tracker_id -> smoothed BGR color
        self.ball_history = deque(maxlen=cfg.WINDOW + 1)
        self.ball_color = None
        self.ball_track = None                # ball_track.BallTrack, created on the first frame (needs the size)
        self.frames_seen = 0
        self.last_cues = {}                   # extra numbers about the latest frame (see _draw_people), for extract_cues.py

    # ---------------------------------------------------------------- one frame
    def process_frame(self, frame, idx):
        if self.ball_track is None:
            self.ball_track = ball_track.BallTrack((frame.shape[1], frame.shape[0]))
        self.frames_seen = idx + 1
        raw = frame                   # untouched frame (the annotated copy is made below)

        people, ball_candidates = self._detect(frame)
        ball, found_by = self.finder.find(frame, idx, ball_candidates)
        ball_state = self._follow_ball(idx, ball, found_by, raw, people)

        frame = frame.copy()
        ball_xy = (int((ball.xyxy[0, 0] + ball.xyxy[0, 2]) / 2),
                   int((ball.xyxy[0, 1] + ball.xyxy[0, 3]) / 2)) if len(ball) > 0 else None
        frame, team_boxes, fallen_boxes, ref_in_frame, self.last_cues = self._draw_people(frame, people, ball, ball_xy)
        frame = self._draw_ball(frame, ball, ball_state)

        if self.stoppages is not None:
            frame = self.stoppages.process_frame(frame, idx, ball_xy, ball_state,
                                                 fallen_boxes, team_boxes, ref_in_frame)
        return frame

    # ------------------------------------------------------------------ detection
    def _detect(self, frame):
        """One model pass: tracked people, and this frame's ball candidates."""
        result = self.model(frame, imgsz=cfg.DETECT_IMGSZ, conf=min(cfg.PERSON_CONF, cfg.BALL_CONF),
                            verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        is_person = np.isin(detections.class_id, self.person_ids) & (detections.confidence >= cfg.PERSON_CONF)
        is_ball = np.isin(detections.class_id, self.ball_ids) & (detections.confidence >= cfg.BALL_CONF)
        people = self.tracker.update_with_detections(detections[is_person])
        return people, detections[is_ball]

    def _follow_ball(self, idx, ball, found_by, raw, people):
        """Bridge short gaps, notice a ball leaving the frame, log coverage."""
        # (pixels, on purpose: metrics.center_m is in metres)
        real_xy = ((ball.xyxy[0, 0] + ball.xyxy[0, 2]) / 2,
                   (ball.xyxy[0, 1] + ball.xyxy[0, 3]) / 2) if len(ball) > 0 else None
        state = self.ball_track.update(idx, real_xy, float(ball.confidence[0]) if len(ball) > 0 else None, found_by)
        if cfg.BRIDGE_BALL and state["status"] == "predicted":
            self.finder.follow(state["xy"])               # the next search crop is centred on the guess
        if self.suspect_saver is not None:
            self.suspect_saver.update(idx, raw, state, people.xyxy)
        return state

    # -------------------------------------------------------------------- drawing
    def _draw_people(self, frame, people, ball, ball_xy):
        """Each person in their own jersey color, the referee highlighted. Also collects the cues
        used to categorize stoppages: opposing-team boxes, players on the ground, referee on screen."""
        # near = metrics.players_near_ball(people, ball, cfg.BALL_RADIUS_PX)   # near-ball detection (switched off)
        near = {}                     # no one is "near": uncomment the line above to re-enable
        nearby_count = 0
        team_boxes, fallen_boxes, ref_in_frame = [], [], False
        player_speeds, ref_feet, n_players = [], [], 0      # extra numbers for extract_cues.py
        ball_visible = len(ball) > 0

        for i, (box, tid, conf) in enumerate(zip(people.xyxy, people.tracker_id, people.confidence)):
            self.color_state[tid] = colors.smooth(self.color_state.get(tid), colors.dominant_bgr(frame, box, torso=True))
            bgr = self.color_state[tid] if self.color_state[tid] is not None else np.array([255, 255, 255.0])

            class_id = int(people.class_id[i])
            is_ref, role, team = self.roles.classify(tid, bgr, class_id)
            if team is not None:
                team_boxes.append((team, box))

            # cues for categorizing stoppages: a referee on screen, a player lying on the ground
            ref_in_frame = ref_in_frame or is_ref
            if not is_ref and stoppage.is_fallen(box):
                fallen_boxes.append(box)

            pos = metrics.feet_m(box)
            if self.history[tid]:
                self.distance[tid] += float(np.linalg.norm(pos - self.history[tid][-1]))
            self.history[tid].append(pos)
            if is_ref:
                ref_feet.append(drawing.feet_of(box))
            else:
                n_players += 1
                if len(self.history[tid]) >= 2:
                    player_speeds.append(metrics.speed_kmh(self.history[tid], self.fps))

            is_near = i in near and (cfg.INCLUDE_REFEREE_NEAR or not is_ref)
            if is_near:
                nearby_count += 1
            text = (f"{role} #{tid} {colors.color_name(bgr)} {metrics.speed_kmh(self.history[tid], self.fps):.1f}km/h "
                    f"{self.distance[tid]:.0f}m {conf:.2f}")
            if is_near:
                text += f" NEAR {near[i]:.0f}px"

            det = people[i]
            if is_ref:
                # referee: always highlighted, regardless of distance to the ball
                frame = drawing.highlight_player(frame, box, color=cfg.REF_HIGHLIGHT_BGR)
                draw_bgr = np.array(cfg.REF_HIGHLIGHT_BGR, dtype=float)
                thickness = 5
            elif is_near:
                # inside the radius: highlight color, filled ellipse, line to the ball
                frame = drawing.highlight_player(frame, box, ball_xy)
                draw_bgr = np.array(cfg.HIGHLIGHT_BGR, dtype=float)
                thickness = 5
            else:
                # outside the radius: own jersey color, thin (when a ball is visible) so it recedes
                draw_bgr = bgr
                thickness = 4 if is_ref else (1 if ball_visible else 2)
            frame = sv.EllipseAnnotator(color=drawing.as_sv_color(draw_bgr), thickness=thickness).annotate(frame, det)
            # frame = drawing.draw_label(frame, det, text, draw_bgr, sv.Position.BOTTOM_CENTER)  # player label (off)
        extras = {"n_players": n_players, "ref_in_frame": ref_in_frame, "ref_feet": ref_feet,
                  "mean_speed_kmh": float(np.mean(player_speeds)) if player_speeds else None}
        return frame, team_boxes, fallen_boxes, ref_in_frame, extras

    def _draw_ball(self, frame, ball, ball_state):
        """The detected ball in its own color with a constant highlight; a predicted ball as a dashed marker."""
        if len(ball) > 0:
            self.ball_color = colors.smooth(self.ball_color, colors.dominant_bgr(frame, ball.xyxy[0], torso=False))
            bgr = self.ball_color if self.ball_color is not None else np.array([255, 255, 255.0])
            self.ball_history.append(metrics.center_m(ball.xyxy[0]))
            text = (f"ball {colors.color_name(bgr)} {metrics.speed_kmh(self.ball_history, self.fps):.0f}km/h "
                    f"{ball.confidence[0]:.2f}")
            frame = drawing.highlight_ball(frame, ball.xyxy[0])
            frame = sv.BoxAnnotator(color=drawing.as_sv_color(bgr), thickness=2).annotate(frame, ball)
            frame = drawing.draw_label(frame, ball, text, bgr, sv.Position.TOP_CENTER)

            # radius circle around the ball + count of nearby players (switched off)
            # cx = int((ball.xyxy[0, 0] + ball.xyxy[0, 2]) / 2)
            # cy = int((ball.xyxy[0, 1] + ball.xyxy[0, 3]) / 2)
            # cv2.circle(frame, (cx, cy), int(cfg.BALL_RADIUS_PX), cfg.HIGHLIGHT_BGR, 2, cv2.LINE_AA)
            # cv2.putText(frame, f"Players near ball: {nearby_count}", (16, 32),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        # predicted ball: a dashed marker (clearly different from a detection)
        if cfg.BRIDGE_BALL and ball_state["status"] == "predicted":
            frame = ball_track.draw_predicted(frame, ball_state["xy"], ball_state["gap"], cfg.SHOW_PREDICTED_BGR)
        return frame
