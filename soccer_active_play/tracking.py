"""Player tracker, ball tracker and referee/team classifier, all camera-motion aware."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .camera import apply
from collections import Counter

from .detectors import BALL, GOALKEEPER, PLAYER, REFEREE


def _warp_box(box, M):
    x1, y1, x2, y2 = box
    p = apply(M, [[x1, y1], [x2, y1], [x1, y2], [x2, y2]])
    return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])


def _iou(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def torso_color(frame, box):
    """Mean Lab colour of the upper body with grass pixels removed (None if too few pixels)."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    h, w = y2 - y1, x2 - x1
    if h < 12 or w < 4:
        return None
    crop = frame[max(y1 + int(.15 * h), 0):max(y1 + int(.5 * h), 1), max(x1 + int(.2 * w), 0):max(x2 - int(.2 * w), 1)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    not_grass = ~((hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 40))
    if not_grass.sum() < 10:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab[not_grass].mean(0)


class Track:
    def __init__(self, tid, box, label):
        self.id = tid
        self.box = np.asarray(box, float)
        self.vel = np.zeros(2)
        self.hits, self.missed = 1, 0
        self.label_votes = Counter({label: 1})  # detector class votes over the track's lifetime
        self.color_ref = False                  # referee guess from jersey colour (only when detector has no referee class)
        self.team = -1
        self.color_sum, self.color_n = np.zeros(3), 0
        self.ref_votes, self.votes = 0, 0

    @property
    def det_label(self):
        return self.label_votes.most_common(1)[0][0]

    @property
    def role(self):
        lab = self.det_label
        if lab in (REFEREE, GOALKEEPER):
            return lab
        return REFEREE if self.color_ref else PLAYER

    @property
    def foot(self):
        return (self.box[0] + self.box[2]) / 2, self.box[3]

    @property
    def h(self):
        return self.box[3] - self.box[1]

    @property
    def color_mean(self):
        return self.color_sum / max(self.color_n, 1)


class PlayerTracker:
    """IoU + distance Hungarian matching on camera-compensated predictions."""

    def __init__(self, max_missed=45, min_hits=3, max_coast_output=3):
        self.tracks: list[Track] = []
        self.next_id = 1
        self.max_missed, self.min_hits, self.max_coast_output = max_missed, min_hits, max_coast_output
        self.frame_i = 0

    def update(self, dets, M, frame):
        self.frame_i += 1
        # 1) move existing tracks into the current frame (camera pan/zoom compensation + own velocity)
        preds = []
        for t in self.tracks:
            b = _warp_box(t.box, M)
            c = (b[:2] + b[2:]) / 2
            sh = np.concatenate([t.vel, t.vel])
            preds.append(b + sh)
        # 2) associate
        matches, un_t, un_d = [], list(range(len(self.tracks))), list(range(len(dets)))
        if self.tracks and dets:
            P = np.array(preds)
            D = np.array([d.box for d in dets])
            iou = _iou(P, D)
            pc, dc = (P[:, :2] + P[:, 2:]) / 2, (D[:, :2] + D[:, 2:]) / 2
            th = np.maximum(P[:, 3] - P[:, 1], 8.0)
            dist = np.linalg.norm(pc[:, None] - dc[None], axis=2) / (1.2 * th[:, None])
            cost = 0.5 * (1 - iou) + 0.5 * np.minimum(dist, 1)
            cost[dist > 1] = 1e3
            ri, ci = linear_sum_assignment(cost)
            for r, c in zip(ri, ci):
                if cost[r, c] < 0.8:
                    matches.append((r, c))
            un_t = [i for i in range(len(self.tracks)) if i not in {m[0] for m in matches}]
            un_d = [i for i in range(len(dets)) if i not in {m[1] for m in matches}]
        # 3) update
        for r, c in matches:
            t, d = self.tracks[r], dets[c]
            old_c = (_warp_box(t.box, M)[:2] + _warp_box(t.box, M)[2:]) / 2
            new = 0.65 * d.box + 0.35 * preds[r]
            new_c = (new[:2] + new[2:]) / 2
            t.vel = 0.7 * t.vel + 0.3 * (new_c - old_c)
            t.box = new
            t.hits += 1
            t.missed = 0
            t.label_votes[d.label] += 1
            if t.hits % 3 == 0 or t.color_n < 3:
                col = torso_color(frame, d.box)
                if col is not None:
                    t.color_sum += col
                    t.color_n += 1
        for r in un_t:
            t = self.tracks[r]
            t.box = preds[r]
            t.vel *= 0.85
            t.missed += 1
        for c in un_d:
            d = dets[c]
            if d.score >= 0.3:
                self.tracks.append(Track(self.next_id, d.box, d.label))
                self.next_id += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return [t for t in self.tracks if t.hits >= self.min_hits and t.missed <= self.max_coast_output]


class RoleClassifier:
    """Team split from torso colour (and a referee guess only when the detector has no referee class).

    trained_roles=True  (detector outputs referee/goalkeeper): roles come from the detector; here we only
        split the *outfield players* into two teams with 2-cluster k-means.
    trained_roles=False (colour baseline): 3-cluster k-means; a small, far-away cluster is flagged referee.
    """

    def __init__(self, every=15, min_tracks=6, min_dist=40.0, trained_roles=False):
        self.every, self.min_tracks, self.min_dist, self.trained_roles = every, min_tracks, min_dist, trained_roles
        self.prev_cent = None  # team centroids from the last clustering, to keep team 0/1 identities stable

    def _team_order(self, c0, c1):
        """Return (c_team0, c_team1) so that team ids don't swap between re-clusterings (k-means labels are arbitrary)."""
        if self.prev_cent is not None:
            p0, p1 = self.prev_cent
            if np.linalg.norm(c0 - p0) + np.linalg.norm(c1 - p1) > np.linalg.norm(c0 - p1) + np.linalg.norm(c1 - p0):
                c0, c1 = c1, c0
        else:
            if c0[0] > c1[0]:  # first time: brighter kit = team 0 (arbitrary but deterministic)
                c0, c1 = c1, c0
        self.prev_cent = (c0.copy(), c1.copy())
        return c0, c1

    def update(self, frame_i, tracks):
        if frame_i % self.every:
            return
        T = [t for t in tracks if t.color_n >= 4 and t.role in (PLAYER, REFEREE) and
             (t.det_label != REFEREE) and (t.det_label != GOALKEEPER)]
        if len(T) < self.min_tracks:
            return
        X = np.array([t.color_mean for t in T], np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        if self.trained_roles:
            _, lab, cent = cv2.kmeans(X, 2, None, crit, 8, cv2.KMEANS_PP_CENTERS)
            c0, c1 = self._team_order(cent[0], cent[1])
            for t in T:
                t.team = int(np.linalg.norm(t.color_mean - c1) < np.linalg.norm(t.color_mean - c0))
            return
        # colour-only mode: k=3, two big clusters = teams, small far cluster = referee / odd kit
        _, lab, cent = cv2.kmeans(X, 3, None, crit, 8, cv2.KMEANS_PP_CENTERS)
        lab = lab.ravel()
        sizes = np.bincount(lab, minlength=3)
        order = np.argsort(-sizes)
        team_ids, odd = list(order[:2]), order[2]
        odd_far = min(np.linalg.norm(cent[odd] - cent[k]) for k in team_ids) > self.min_dist
        odd_is_ref = sizes[odd] <= max(2, int(0.15 * len(T))) and odd_far
        c0, c1 = self._team_order(cent[team_ids[0]], cent[team_ids[1]])
        for t, l in zip(T, lab):
            is_ref = bool(l == odd and odd_is_ref)
            t.votes += 1
            t.ref_votes += is_ref
            t.color_ref = t.votes >= 2 and t.ref_votes / t.votes >= 0.6   # sticky
            if is_ref:
                t.team = -1
            else:
                t.team = int(np.linalg.norm(t.color_mean - c1) < np.linalg.norm(t.color_mean - c0))


class BallTracker:
    """Single-ball tracker with track confirmation. Gates on a camera-compensated prediction and coasts briefly.

    A lone detection never becomes "the ball" on its own: it starts a tentative hypothesis that has to be
    re-detected `confirm_hits` times (within the gate, with at most `max_tentative_gap` misses in between) before
    it is reported. Only a very confident detection (>= `strong_conf`) is trusted immediately. This stops one false
    positive (a shorts logo, a sock, a speck on the turf) from dragging the ball away and then blocking the real
    ball for the whole coasting period.

    While the confirmed ball is coasting (not detected), a hypothesis elsewhere that gets confirmed, or a strong
    detection, replaces it straight away instead of waiting for the coast to expire.

    When choosing between competing hypotheses, detections near the horizontal centre are favoured: a VEO/HUDL-style
    operator/auto-pan keeps the ball roughly centred.
    """

    def __init__(self, max_missed=8, base_gate=60.0, confirm_hits=3, max_tentative_gap=3, strong_conf=0.6):
        self.pos, self.vel, self.missed = None, np.zeros(2), 0
        self.max_missed, self.base_gate = max_missed, base_gate
        self.confirm_hits, self.max_tentative_gap, self.strong_conf = confirm_hits, max_tentative_gap, strong_conf
        self.tentative = []  # dicts: pos, vel, hits, missed, score

    def _gate(self, vel, missed):
        return self.base_gate + 3 * np.linalg.norm(vel) + 15 * missed

    def _confirm(self, pos, vel):
        self.pos, self.vel, self.missed = np.asarray(pos, float).copy(), np.asarray(vel, float).copy(), 0
        self.tentative = []

    def update(self, cands, M, W):
        pts = np.array([[(d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2] for d in cands]).reshape(-1, 2)
        sc = np.array([d.score for d in cands], float)
        used = np.zeros(len(pts), bool)

        # 1. confirmed ball: match the best detection inside the gate
        if self.pos is not None:
            self.pos = apply(M, self.pos)[0]
            pred = self.pos + self.vel
            matched = False
            if len(pts):
                gate = min(self._gate(self.vel, self.missed), 0.35 * W)
                dist = np.linalg.norm(pts - pred, axis=1)
                cost = np.where(dist <= gate, dist / gate - 0.7 * sc, 1e9)
                j = int(np.argmin(cost))
                if cost[j] < 1e8:
                    step = (pts[j] - self.pos) / (self.missed + 1)
                    self.vel = 0.5 * self.vel + 0.5 * step
                    self.pos, self.missed, matched = pts[j].copy(), 0, True
                    used[j] = True
            if not matched:
                self.missed += 1
                self.vel = self.vel * 0.9
                self.pos = pred
                if self.missed > self.max_missed:
                    self.pos, self.vel, self.missed = None, np.zeros(2), 0

        # 2. tentative hypotheses: warp, match leftover detections, age out
        for t in self.tentative:
            t["pos"] = apply(M, t["pos"])[0]
            t["pred"] = t["pos"] + t["vel"]
            t["hit"] = False
        for t in sorted(self.tentative, key=lambda t: -t["hits"]):
            free = np.flatnonzero(~used)
            if not len(free):
                break
            gate = min(self._gate(t["vel"], t["missed"]), 0.35 * W)
            dist = np.linalg.norm(pts[free] - t["pred"], axis=1)
            k = int(np.argmin(dist))
            if dist[k] <= gate:
                j = free[k]
                step = (pts[j] - t["pos"]) / (t["missed"] + 1)
                t["vel"] = 0.5 * t["vel"] + 0.5 * step
                t["pos"], t["missed"], t["hit"] = pts[j].copy(), 0, True
                t["hits"] += 1
                t["score"] = max(t["score"], float(sc[j]))
                used[j] = True
        for t in self.tentative:
            if not t["hit"]:
                t["missed"] += 1
                t["pos"] = t["pred"]
                t["vel"] = t["vel"] * 0.9
        self.tentative = [t for t in self.tentative if t["missed"] <= self.max_tentative_gap]
        for j in np.flatnonzero(~used):
            self.tentative.append({"pos": pts[j].copy(), "vel": np.zeros(2), "hits": 1, "missed": 0,
                                   "score": float(sc[j]), "hit": True})

        # 3. promote a hypothesis when there is no ball, or the ball is only being predicted
        if self.pos is None or self.missed > 0:
            ready = [t for t in self.tentative if t["hit"] and (t["hits"] >= self.confirm_hits or t["score"] >= self.strong_conf)]
            if ready:
                centre = lambda t: 1 - 0.3 * abs(t["pos"][0] - W / 2) / (W / 2)
                best = max(ready, key=lambda t: (t["hits"] + t["score"]) * centre(t))
                self._confirm(best["pos"], best["vel"])

        if self.pos is None:
            return None
        return {"x": float(self.pos[0]), "y": float(self.pos[1]), "missed": self.missed}
