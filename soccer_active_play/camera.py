"""Global camera-motion estimation for a panning (and slightly zooming) fixed-position camera.

Each frame we track background features (people masked out) and fit a similarity transform
M_t that maps frame t-1 pixel coordinates to frame t. The cumulative transform C_t maps frame t
coordinates into the frame-0 ("pitch") reference, so trails and tracks stay glued to the pitch while
the camera pans.
"""
from __future__ import annotations

import cv2
import numpy as np


class CameraMotion:
    def __init__(self, scale=0.5, max_corners=500):
        self.s = scale
        self.max_corners = max_corners
        self.prev = None
        self.cum = np.eye(3)
        self.last_good = np.eye(3)

    def update(self, frame, prev_boxes=()):
        """Returns (M 3x3 prev->cur, C 3x3 cur->reference, ok)."""
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        M = np.eye(3)
        ok = False
        if self.prev is not None:
            mask = np.full(gray.shape, 255, np.uint8)
            for b in prev_boxes:
                x1, y1, x2, y2 = [int(v * self.s) for v in b]
                pad = 3
                cv2.rectangle(mask, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), 0, -1)
            p0 = cv2.goodFeaturesToTrack(self.prev, self.max_corners, 0.01, 8, mask=mask)
            if p0 is not None and len(p0) >= 12:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, p0, None, winSize=(21, 21), maxLevel=3)
                good = st.ravel() == 1
                if good.sum() >= 12:
                    A, inl = cv2.estimateAffinePartial2D(p0[good], p1[good], method=cv2.RANSAC,
                                                         ransacReprojThreshold=2.0)
                    if A is not None and inl is not None and inl.sum() >= 10:
                        scale = float(np.hypot(A[0, 0], A[1, 0]))
                        if 0.9 < scale < 1.1 and abs(A[0, 2]) < 0.3 * gray.shape[1] * 1.0:
                            M[:2] = A
                            M[:2, 2] /= self.s  # translation back to full-resolution pixels
                            ok = True
            if ok:
                self.last_good = M.copy()
            else:  # featureless frame (mostly grass): coast on damped last motion
                M = np.eye(3)
                M[:2, 2] = self.last_good[:2, 2] * 0.8
                self.last_good = M.copy()
        self.prev = gray
        self.cum = self.cum @ np.linalg.inv(M)
        return M, self.cum.copy(), ok


def apply(M, pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    return pts @ M[:2, :2].T + M[:2, 2]
