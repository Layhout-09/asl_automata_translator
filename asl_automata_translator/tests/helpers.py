"""Synthetic landmark helpers for TESTING CODE PATHS ONLY.
They are not ASL data and say nothing about recognition accuracy."""
from __future__ import annotations

import numpy as np

from core.types import HandFrame, HandObservation

FPS = 30.0
ASPECT = 4 / 3
_rng = np.random.default_rng(1)
BASE = _rng.normal(0, 0.03, (21, 3)).astype("float32")
BASE[0] = 0
BASE[9] = [0.0, -0.1, 0.0]           # palm size = 0.1 (normalised image units)


def hand(x=0.5, y=0.5, side="Right", score=0.95, shape=0.0) -> HandObservation:
    lm = BASE.copy() + shape
    lm[0] = 0
    return HandObservation(side, score, lm + np.array([x, y, 0.0], dtype="float32"))


def frame(t, x=0.5, y=0.5, side="Right", **kw) -> HandFrame:
    return HandFrame(t, [hand(x, y, side, **kw)])


def empty(t) -> HandFrame:
    return HandFrame(t, [])


def still(t0, dur, x=0.5, y=0.5, side="Right"):
    n = int(dur * FPS)
    return [frame(t0 + i / FPS, x, y, side) for i in range(n)]


def absent(t0, dur):
    return [empty(t0 + i / FPS) for i in range(int(dur * FPS))]


def path_frames(t0, pts_palms, speed_palms_per_s=8.0, side="Right"):
    """Move the whole hand along a polyline given in PALM units (y down, aspect-corrected)."""
    pts = [np.array(p, float) for p in pts_palms]
    frames, t = [], t0
    pos = pts[0].copy()
    for a, b in zip(pts[:-1], pts[1:]):
        dist = np.linalg.norm(b - a)
        n = max(2, int(dist / speed_palms_per_s * FPS))
        for i in range(n):
            pos = a + (b - a) * (i / n)
            frames.append(frame(t, 0.3 + pos[0] * 0.1 / ASPECT, 0.3 + pos[1] * 0.1, side))
            t += 1 / FPS
    frames.append(frame(t, 0.3 + b[0] * 0.1 / ASPECT, 0.3 + b[1] * 0.1, side))
    return frames


Z_PATH = [(0, 0), (4, 0), (0, 4), (4, 4)]            # top bar, diagonal down-left, bottom bar
J_PATH = [(2, 0), (2, 4), (0, 6)]                    # down, then curve down-left


class StubStatic:
    """Pretends to be a trained StaticClassifier; returns whatever `label` is set to."""
    def __init__(self, label="A", conf=0.95):
        self.label, self.conf = label, conf

    def predict_hand(self, hand):
        return self.label, self.conf


class StubDynamic:
    def __init__(self, label="HELP", conf=0.9):
        self.label, self.conf, self.calls = label, conf, 0

    def predict_clip(self, frames, dominant=None):
        self.calls += 1
        return self.label, self.conf
