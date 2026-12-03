"""Shared data containers. No OpenCV / MediaPipe dependency, so every module
(and every unit test) can use them."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class HandObservation:
    """One detected hand. ``handedness`` is the signer's real hand ("Left"/"Right")
    because the camera image is mirrored *before* detection (selfie view)."""
    handedness: str
    score: float
    landmarks: np.ndarray  # (21, 3): x, y normalised to image size, z relative depth

    def __post_init__(self) -> None:
        self.landmarks = np.asarray(self.landmarks, dtype=np.float32).reshape(21, 3)

    def to_dict(self) -> dict:
        return {"handedness": self.handedness, "score": round(float(self.score), 4),
                "landmarks": np.round(self.landmarks, 5).tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "HandObservation":
        return cls(d["handedness"], float(d["score"]), np.array(d["landmarks"], dtype=np.float32))


@dataclass
class HandFrame:
    """All hands detected in one video frame. ``t`` is in seconds."""
    t: float
    hands: List[HandObservation] = field(default_factory=list)

    def get(self, handedness: str) -> Optional[HandObservation]:
        for h in self.hands:
            if h.handedness == handedness:
                return h
        return None

    def to_dict(self) -> dict:
        return {"t": round(float(self.t), 4), "hands": [h.to_dict() for h in self.hands]}

    @classmethod
    def from_dict(cls, d: dict) -> "HandFrame":
        return cls(float(d["t"]), [HandObservation.from_dict(h) for h in d.get("hands", [])])
