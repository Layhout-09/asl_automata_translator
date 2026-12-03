"""Feature extraction from MediaPipe hand landmarks (pure NumPy, no MediaPipe import).

Per-hand feature vector (HAND_FEATURE_DIM = 99)
  63  landmarks translated so the wrist is the origin and divided by palm size
      (wrist -> middle-finger MCP distance)  => translation and scale invariant
  15  finger joint angles (3 per finger, radians / pi)
  15  relative distances: 10 fingertip-fingertip + 5 fingertip-wrist, in palm units
   6  orientation: palm normal (3) and hand direction wrist->middle MCP (3)

Frame vector for two hands (FRAME_DIM = 210)
  [dominant hand: 99 features + wrist xyz] [other hand: same] [inter-hand 4] [presence 2]
A missing hand contributes zeros and a presence flag of 0.
"""
from __future__ import annotations

from itertools import combinations
from typing import List, Optional, Sequence

import numpy as np

from core.types import HandFrame, HandObservation

ANGLE_TRIPLETS = [(0, 1, 2), (1, 2, 3), (2, 3, 4),
                  (0, 5, 6), (5, 6, 7), (6, 7, 8),
                  (0, 9, 10), (9, 10, 11), (10, 11, 12),
                  (0, 13, 14), (13, 14, 15), (14, 15, 16),
                  (0, 17, 18), (17, 18, 19), (18, 19, 20)]
TIPS = [4, 8, 12, 16, 20]
HAND_FEATURE_DIM = 63 + 15 + 15 + 6
FRAME_DIM = 2 * (HAND_FEATURE_DIM + 3) + 4 + 2
SEQ_SUMMARY_DIM = 9


def palm_size(lm: np.ndarray) -> float:
    return float(max(np.linalg.norm(lm[9] - lm[0]), 1e-6))


def normalize_landmarks(lm: np.ndarray, mirror: bool = False) -> np.ndarray:
    p = (lm - lm[0]) / palm_size(lm)
    if mirror:
        p = p.copy()
        p[:, 0] *= -1.0
    return p.astype(np.float32)


def joint_angles(p: np.ndarray) -> np.ndarray:
    out = np.empty(len(ANGLE_TRIPLETS), dtype=np.float32)
    for i, (a, b, c) in enumerate(ANGLE_TRIPLETS):
        v1, v2 = p[a] - p[b], p[c] - p[b]
        cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
        out[i] = np.arccos(np.clip(cos, -1.0, 1.0)) / np.pi
    return out


def orientation_vectors(p: np.ndarray) -> np.ndarray:
    normal = np.cross(p[5] - p[0], p[17] - p[0])
    normal = normal / (np.linalg.norm(normal) + 1e-9)
    direction = p[9] / (np.linalg.norm(p[9]) + 1e-9)
    return np.concatenate([normal, direction]).astype(np.float32)


def relative_distances(p: np.ndarray) -> np.ndarray:
    d = [np.linalg.norm(p[a] - p[b]) for a, b in combinations(TIPS, 2)]
    d += [np.linalg.norm(p[t] - p[0]) for t in TIPS]
    return np.asarray(d, dtype=np.float32)


def hand_features(lm: np.ndarray, mirror: bool = False) -> np.ndarray:
    p = normalize_landmarks(lm, mirror)
    return np.concatenate([p.ravel(), joint_angles(p), relative_distances(p), orientation_vectors(p)])


def static_features(hand: HandObservation) -> np.ndarray:
    """Single-hand features for fingerspelling. A left hand is mirrored so left- and
    right-handed signers share one model."""
    return hand_features(hand.landmarks, mirror=(hand.handedness == "Left"))


def select_hand(frame: HandFrame, dominant: str = "Right") -> Optional[HandObservation]:
    if not frame.hands:
        return None
    for h in frame.hands:
        if h.handedness == dominant:
            return h
    return max(frame.hands, key=lambda h: h.score)


def other_hand(dominant: str) -> str:
    return "Left" if dominant == "Right" else "Right"


def frame_vector(frame: HandFrame, dominant: str = "Right") -> np.ndarray:
    mirror = dominant == "Left"
    slots, wrists, sizes = [], [], []
    for side in (dominant, other_hand(dominant)):
        h = frame.get(side)
        if h is None:
            slots.append(np.zeros(HAND_FEATURE_DIM + 3, dtype=np.float32))
            wrists.append(None)
            sizes.append(None)
            continue
        w = h.landmarks[0].copy()
        if mirror:
            w[0] = 1.0 - w[0]
        slots.append(np.concatenate([hand_features(h.landmarks, mirror), w]))
        wrists.append(w)
        sizes.append(palm_size(h.landmarks))
    if wrists[0] is not None and wrists[1] is not None:
        rel = (wrists[1] - wrists[0]) / sizes[0]
        inter = np.concatenate([rel, [np.linalg.norm(rel)]])
    else:
        inter = np.zeros(4)
    presence = np.array([wrists[0] is not None, wrists[1] is not None], dtype=np.float32)
    return np.concatenate(slots + [inter.astype(np.float32), presence]).astype(np.float32)


def wrist_speed(prev: Optional[HandFrame], cur: Optional[HandFrame]) -> float:
    """Fastest wrist speed in palm-sizes per second (0 if unknown)."""
    if prev is None or cur is None:
        return 0.0
    dt = cur.t - prev.t
    if dt <= 1e-4:
        return 0.0
    best = 0.0
    for h in cur.hands:
        p = prev.get(h.handedness)
        if p is None:
            continue
        d = np.linalg.norm(h.landmarks[0, :2] - p.landmarks[0, :2]) / palm_size(h.landmarks)
        best = max(best, float(d / dt))
    return best


def resample(seq: np.ndarray, n: int) -> np.ndarray:
    """Linear interpolation of a (T, D) sequence to (n, D)."""
    T = len(seq)
    if T == 1:
        return np.repeat(seq, n, axis=0)
    src = np.linspace(0, T - 1, n)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (src - lo)[:, None]
    return (seq[lo] * (1 - w) + seq[hi] * w).astype(np.float32)


def motion_summary(frames: Sequence[HandFrame], dominant: str = "Right") -> np.ndarray:
    """Per hand slot: path length (palm units) and net displacement xyz; plus duration."""
    out: List[float] = []
    for side in (dominant, other_hand(dominant)):
        pts, size = [], None
        for f in frames:
            h = f.get(side)
            if h is not None:
                pts.append(h.landmarks[0])
                size = size or palm_size(h.landmarks)
        if len(pts) >= 2:
            pts_a = np.array(pts)
            path = float(np.sum(np.linalg.norm(np.diff(pts_a, axis=0), axis=1)) / size)
            net = (pts_a[-1] - pts_a[0]) / size
            if dominant == "Left":
                net[0] *= -1
            out += [path, *net.tolist()]
        else:
            out += [0.0, 0.0, 0.0, 0.0]
    out.append(frames[-1].t - frames[0].t if len(frames) > 1 else 0.0)
    return np.asarray(out, dtype=np.float32)


def sequence_features(frames: Sequence[HandFrame], dominant: str = "Right", n_points: int = 16) -> np.ndarray:
    """Fixed-length feature vector for a whole gesture clip (temporal movement features)."""
    mat = np.stack([frame_vector(f, dominant) for f in frames])
    return np.concatenate([resample(mat, n_points).ravel(), motion_summary(frames, dominant)])


def sequence_feature_dim(n_points: int = 16) -> int:
    return n_points * FRAME_DIM + SEQ_SUMMARY_DIM
