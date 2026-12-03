"""Trajectory quantisation + stroke automata for the dynamic letters J and Z.

Pipeline: fingertip path -> smoothing -> polyline simplification -> direction symbols
(R UR U UL L DL D DR) -> DFA built by subset construction from a stroke NFA.
No training data is needed for this path; thresholds live in config/settings.json.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from automata.models import DIRECTIONS, build_trajectory_recognizers


def direction_symbol(dx: float, dy_up: float) -> str:
    angle = math.atan2(dy_up, dx)                       # 0 = right, counter-clockwise
    return DIRECTIONS[int(round(angle / (math.pi / 4))) % 8]


def _rdp(pts: np.ndarray, eps: float) -> List[int]:
    """Ramer-Douglas-Peucker: indices of the corner points of a polyline."""
    keep = {0, len(pts) - 1}
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        ab = b - a
        norm = np.hypot(ab[0], ab[1])
        seg = pts[i + 1: j]
        if norm < 1e-9:
            d = np.hypot(*(seg - a).T)
        else:
            d = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / norm
        k = int(np.argmax(d))
        if d[k] > eps:
            m = i + 1 + k
            keep.add(m)
            stack += [(i, m), (m, j)]
    return sorted(keep)


def quantize_trajectory(points: np.ndarray, min_stroke: float = 0.9, smooth: int = 3,
                        mirror: bool = False) -> List[str]:
    """points: (N, 2) fingertip positions in *palm-size units*, image y axis pointing down.
    Steps: moving-average smoothing -> polyline simplification (RDP, tolerance 0.4 * min_stroke)
    -> one direction symbol per remaining segment -> segments shorter than `min_stroke`
    palms are dropped (corner artefacts / jitter) -> repeated symbols merged."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return []
    if smooth > 1 and len(pts) >= smooth:
        k = np.ones(smooth) / smooth
        pad = smooth // 2
        padded = np.pad(pts, ((pad, pad), (0, 0)), mode="edge")
        pts = np.stack([np.convolve(padded[:, c], k, mode="valid") for c in range(2)], axis=1)
    idx = _rdp(pts, 0.4 * min_stroke)
    symbols: List[str] = []
    for a, b in zip(idx[:-1], idx[1:]):
        v = pts[b] - pts[a]
        if np.hypot(v[0], v[1]) < min_stroke:
            continue
        dx = -v[0] if mirror else v[0]
        sym = direction_symbol(dx, -v[1])
        if not symbols or symbols[-1] != sym:
            symbols.append(sym)
    return symbols


class TrajectoryLetterRecognizer:
    def __init__(self, letters: Sequence[str] = ("J", "Z"), min_stroke: float = 0.9, smooth: int = 3) -> None:
        self.results = build_trajectory_recognizers(letters)    # subset-construction results
        self.dfas = {L: r.dfa for L, r in self.results.items()}
        self.min_stroke, self.smooth = min_stroke, smooth

    def symbols(self, points: np.ndarray, mirror: bool = False) -> List[str]:
        return quantize_trajectory(points, self.min_stroke, self.smooth, mirror)

    def match(self, symbols: Sequence[str]) -> Optional[str]:
        for letter, dfa in self.dfas.items():
            if dfa.accepts(symbols):
                return letter
        return None

    def classify(self, paths: Dict[str, np.ndarray], mirror: bool = False) -> Optional[str]:
        """paths: letter -> that letter's fingertip path (palm units)."""
        for letter, dfa in self.dfas.items():
            if letter in paths and dfa.accepts(self.symbols(paths[letter], mirror)):
                return letter
        return None
