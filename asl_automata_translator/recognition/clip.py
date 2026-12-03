"""Clip preparation shared by training (preprocess) and live inference, so both see
identical features."""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from core.types import HandFrame
from detection.features import sequence_features, wrist_speed


def trim_clip(frames: Sequence[HandFrame], motion_thr: float = 1.5, margin: int = 2) -> List[HandFrame]:
    """Drop empty frames at both ends, then drop still frames before the first and after
    the last movement (keeps `margin` frames). A clip without movement is kept whole."""
    present = [i for i, f in enumerate(frames) if f.hands]
    if not present:
        return []
    fr = list(frames[present[0]: present[-1] + 1])
    speeds = [0.0] + [wrist_speed(fr[i - 1], fr[i]) for i in range(1, len(fr))]
    moving = [i for i, s in enumerate(speeds) if s > motion_thr]
    if not moving:
        return fr
    return fr[max(0, moving[0] - margin): min(len(fr), moving[-1] + margin + 1)]


def clip_feature_vector(frames: Sequence[HandFrame], dominant: str = "Right",
                        motion_thr: float = 1.5, n_points: int = 16) -> Optional[np.ndarray]:
    fr = trim_clip(frames, motion_thr)
    if len(fr) < 2:
        return None
    return sequence_features(fr, dominant, n_points)
