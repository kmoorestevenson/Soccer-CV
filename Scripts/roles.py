"""
Who is who: referee, goalkeeper, and which team a player is on.

Referee detection uses, in this order of availability: your assigned referee jersey color
and/or the model's "referee" class (either one counts); otherwise automatic jersey-color
clustering. Teams come from your assigned colors, or are learned by clustering jersey colors.
Teams are only used to tell whether opposing players are in contact (stoppage categories).
"""
from collections import Counter, defaultdict, deque

import cv2
import numpy as np
import supervision as sv

import colors
import config as cfg


class RoleClassifier:
    def __init__(self, model, source):
        self.model = model
        self.ref_class_ids = [i for i, n in model.names.items() if "referee" in str(n).lower()]
        self.gk_class_ids = [i for i, n in model.names.items() if "keeper" in str(n).lower()]
        print("Model classes:", model.names)
        self.user_colors = colors.prompt_for_jersey_colors()

        self.centers = self.referee_cluster = None
        if "REF" in self.user_colors or self.ref_class_ids:
            if "REF" in self.user_colors:
                print("Using your assigned referee jersey color.")
            if self.ref_class_ids:
                print("Using the model's referee class:", self.ref_class_ids)
        else:
            print("Pass 1: learning jersey colors...")
            self.centers, self.referee_cluster = self._fit_referee_clusters(source)

        if "Team A" in self.user_colors and "Team B" in self.user_colors:
            self.team_labs = {"Team A": self.user_colors["Team A"], "Team B": self.user_colors["Team B"]}
        else:
            print("Learning team colors...")
            self.team_labs = self._fit_team_centers(source)

        self.role_votes = defaultdict(lambda: deque(maxlen=cfg.ROLE_VOTES))   # tracker_id -> [is_referee, ...]
        self.team_votes = defaultdict(lambda: deque(maxlen=cfg.ROLE_VOTES))   # tracker_id -> recent team names

    # ------------------------------------------------------------- learning (pass 1)
    def _fit_referee_clusters(self, path, max_samples=40, stride=30):
        """Cluster jersey colors into 3 groups (team A, team B, referee).
        The smallest cluster is the referee: ~1-3 of them vs ~20 players per frame."""
        samples = []
        for i, frame in enumerate(sv.get_video_frames_generator(path, stride=stride)):
            if i >= max_samples:
                break
            det = sv.Detections.from_ultralytics(
                self.model(frame, imgsz=cfg.DETECT_IMGSZ, conf=0.25, verbose=False)[0])
            for box in det.xyxy[np.isin(det.class_id, cfg.PERSON_IDS)]:
                c = colors.dominant_bgr(frame, box)
                if c is not None:
                    samples.append(colors.lab_of(c))
        if len(samples) < 3:
            return None, None
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
        _, labels, centers = cv2.kmeans(np.array(samples, np.float32), 3, None, criteria, 5,
                                        cv2.KMEANS_PP_CENTERS)
        return centers, int(np.argmin(np.bincount(labels.ravel(), minlength=3)))

    def _fit_team_centers(self, path, max_samples=40, stride=30):
        """Cluster the jersey colors of people who are not referees or goalkeepers into 2 groups.
        Returns {"Team A": lab, "Team B": lab} or {}."""
        samples = []
        for i, frame in enumerate(sv.get_video_frames_generator(path, stride=stride)):
            if i >= max_samples:
                break
            det = sv.Detections.from_ultralytics(
                self.model(frame, imgsz=cfg.DETECT_IMGSZ, conf=cfg.PERSON_CONF, verbose=False)[0])
            for box, cid in zip(det.xyxy, det.class_id):
                cid = int(cid)
                if cid not in cfg.PERSON_IDS or cid in self.ref_class_ids or cid in self.gk_class_ids:
                    continue
                c = colors.dominant_bgr(frame, box)
                if c is None:
                    continue
                lab = colors.lab_of(c)
                if "REF" in self.user_colors and colors.match_user_color(self.user_colors, c) == "REF":
                    continue
                if self.centers is not None and \
                        int(np.argmin(np.linalg.norm(self.centers - lab, axis=1))) == self.referee_cluster:
                    continue
                samples.append(lab)
        if len(samples) < 4:
            return {}
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
        _, _, cen = cv2.kmeans(np.array(samples, np.float32), 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
        return {"Team A": cen[0], "Team B": cen[1]}

    # ----------------------------------------------------------------- per person
    def _looks_like_referee(self, bgr):
        if self.centers is None:
            return False
        d = np.linalg.norm(self.centers - colors.lab_of(bgr), axis=1)
        return int(np.argmin(d)) == self.referee_cluster

    def classify(self, tid, bgr, class_id):
        """Decide one tracked person's role from their smoothed jersey color and model class.
        Returns (is_referee, role_text, team_name_or_None). The referee vote is smoothed over
        recent frames to avoid flicker; teams are left out for referees and goalkeepers."""
        matched = colors.match_user_color(self.user_colors, bgr)   # "REF" / "Team A" / "Team B" / None
        if "REF" in self.user_colors or self.ref_class_ids:
            self.role_votes[tid].append(matched == "REF" or class_id in self.ref_class_ids)
        else:
            self.role_votes[tid].append(self._looks_like_referee(bgr))
        is_ref = sum(self.role_votes[tid]) > len(self.role_votes[tid]) / 2
        if is_ref:
            role = "REF"
        elif matched in ("Team A", "Team B"):
            role = matched
        else:
            role = str(self.model.names.get(class_id, "player"))

        team = None
        if self.team_labs and not is_ref and class_id not in self.gk_class_ids:
            lab = colors.lab_of(bgr)
            self.team_votes[tid].append(min(self.team_labs, key=lambda k: np.linalg.norm(self.team_labs[k] - lab)))
            team = Counter(self.team_votes[tid]).most_common(1)[0][0]
        return is_ref, role, team
