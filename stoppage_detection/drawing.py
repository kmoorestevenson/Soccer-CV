"""
Drawing helpers: highlights on players and the ball, and text labels.
"""
import cv2
import supervision as sv

import config as cfg


def feet_of(box):
    return (int((box[0] + box[2]) / 2), int(box[3]))


def highlight_player(frame, box, ball_xy=None, color=cfg.HIGHLIGHT_BGR):
    """Translucent filled ellipse at the feet; optional thin line to the ball."""
    x1, _, x2, y2 = (int(v) for v in box)
    w = x2 - x1
    feet = feet_of(box)
    overlay = frame.copy()
    cv2.ellipse(overlay, feet, (max(int(w * 0.6), 8), max(int(w * 0.2), 4)),
                0, 0, 360, color, -1, cv2.LINE_AA)
    frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
    if ball_xy is not None:
        cv2.line(frame, feet, ball_xy, color, 1, cv2.LINE_AA)
    return frame


def highlight_ball(frame, ball_box, color=cfg.BALL_HIGHLIGHT_BGR):
    """Translucent filled circle with a solid outline around the ball."""
    cx, cy = int((ball_box[0] + ball_box[2]) / 2), int((ball_box[1] + ball_box[3]) / 2)
    r = max(int(max(ball_box[2] - ball_box[0], ball_box[3] - ball_box[1])), 12)
    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), r, color, -1, cv2.LINE_AA)
    frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)
    cv2.circle(frame, (cx, cy), r, color, 3, cv2.LINE_AA)
    return frame


def as_sv_color(bgr):
    b, g, r = (int(c) for c in bgr)
    return sv.Color(r=r, g=g, b=b)


def text_color_for(bgr):
    luminance = 0.114 * bgr[0] + 0.587 * bgr[1] + 0.299 * bgr[2]
    return sv.Color.BLACK if luminance > 140 else sv.Color.WHITE


def draw_label(frame, det, text, bgr, position):
    annotator = sv.LabelAnnotator(
        color=as_sv_color(bgr), text_color=text_color_for(bgr),
        text_scale=0.45, text_position=position,
    )
    return annotator.annotate(frame, det, [text])
