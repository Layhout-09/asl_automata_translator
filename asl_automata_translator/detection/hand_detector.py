"""MediaPipe hand detection -> HandFrame.

Preferred backend: MediaPipe *Tasks* HandLandmarker (needs models/hand_landmarker.task,
download with ``python -m detection.download_model``).
Fallback backend: legacy ``mediapipe.solutions.hands`` (deprecated but still shipped in
many releases) so the application still starts if the .task file is missing.

The caller must pass a *mirrored* (selfie) image. MediaPipe assumes mirrored input, so
its "Left"/"Right" labels then match the signer's real hands.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from core.types import HandFrame, HandObservation

log = logging.getLogger("detection")


class DetectorUnavailable(RuntimeError):
    pass


class HandDetector:
    def __init__(self, model_path: Optional[Path] = None, max_hands: int = 2,
                 min_detection_confidence: float = 0.6, min_presence_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5, min_hand_score: float = 0.6) -> None:
        self.min_hand_score = min_hand_score
        self.backend = ""
        self._last_ms = -1
        try:
            import mediapipe as mp  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise DetectorUnavailable("MediaPipe is not installed. Run: pip install -r requirements.txt") from exc
        self._mp = mp
        if model_path and Path(model_path).exists():
            self._init_tasks(Path(model_path), max_hands, min_detection_confidence,
                             min_presence_confidence, min_tracking_confidence)
        elif hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            log.warning("hand_landmarker.task not found; using the legacy mediapipe.solutions.hands API")
            self._hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=max_hands,
                                                   model_complexity=1,
                                                   min_detection_confidence=min_detection_confidence,
                                                   min_tracking_confidence=min_tracking_confidence)
            self.backend = "legacy"
        else:
            raise DetectorUnavailable("Hand model missing. Run: python -m detection.download_model")

    def _init_tasks(self, path: Path, max_hands: int, det: float, pres: float, trk: float) -> None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO, num_hands=max_hands,
            min_hand_detection_confidence=det, min_hand_presence_confidence=pres,
            min_tracking_confidence=trk)
        self._landmarker = vision.HandLandmarker.create_from_options(opts)
        self.backend = "tasks"

    def detect(self, bgr, t: float) -> HandFrame:
        """``bgr``: mirrored OpenCV frame; ``t``: timestamp in seconds."""
        import cv2
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        raw = []
        if self.backend == "tasks":
            ms = max(int(t * 1000), self._last_ms + 1)
            self._last_ms = ms
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self._landmarker.detect_for_video(img, ms)
            for lms, cats in zip(res.hand_landmarks, res.handedness):
                raw.append((cats[0].category_name, float(cats[0].score),
                            np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)))
        else:
            rgb.flags.writeable = False
            res = self._hands.process(rgb)
            if res.multi_hand_landmarks:
                for lms, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    c = hd.classification[0]
                    raw.append((c.label, float(c.score), np.array([[p.x, p.y, p.z] for p in lms.landmark], dtype=np.float32)))
        best: Dict[str, HandObservation] = {}
        for label, score, arr in raw:
            if score < self.min_hand_score:
                continue
            if label not in best or score > best[label].score:   # one hand per side
                best[label] = HandObservation(label, score, arr)
        return HandFrame(t, list(best.values()))

    def close(self) -> None:
        for attr in ("_landmarker", "_hands"):
            obj = getattr(self, attr, None)
            if obj is not None:
                obj.close()
