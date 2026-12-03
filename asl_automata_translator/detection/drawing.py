"""Landmark drawing without depending on MediaPipe drawing utilities."""
from __future__ import annotations

import cv2

from core.types import HandFrame

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
COLORS = {"Right": (80, 220, 80), "Left": (255, 160, 60)}


def draw_hands(bgr, frame: HandFrame):
    h, w = bgr.shape[:2]
    for hand in frame.hands:
        color = COLORS.get(hand.handedness, (200, 200, 200))
        pts = [(int(x * w), int(y * h)) for x, y, _z in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(bgr, pts[a], pts[b], color, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(bgr, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(bgr, f"{hand.handedness} {hand.score:.2f}", (pts[0][0] - 20, pts[0][1] + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return bgr
