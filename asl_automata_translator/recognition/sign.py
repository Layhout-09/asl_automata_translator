"""Vocabulary mode: segment hand activity into clips and classify each clip."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from automata.dfa import DFA
from core.types import HandFrame
from .labels import IDLE_LABEL
from .segmentation import DynamicGestureSegmenter


@dataclass
class SignResult:
    commit: Optional[str] = None
    confidence: float = 0.0
    note: str = ""
    segment_active: bool = False
    segment_frames: int = 0


class SignRecognizer:
    def __init__(self, settings: Dict, dynamic_model, lifecycle: Optional[DFA] = None) -> None:
        self.cfg = settings["dynamic_segmentation"]
        self.model = dynamic_model
        self.dominant = settings["signer"]["dominant_hand"]
        self.seg = DynamicGestureSegmenter(self.cfg, lifecycle)

    def reset(self) -> None:
        self.seg.reset()

    def process(self, frame: HandFrame, speed: float) -> SignResult:
        seg = self.seg.update(frame, speed)
        res = SignResult()
        if seg is not None:
            if self.model is None:
                self.seg.resolve(False, frame.t)
                res.note = "Dynamic model not trained: cannot classify signs."
            else:
                label, conf = self.model.predict_clip(seg.frames, self.dominant)
                res.confidence = conf
                if label == IDLE_LABEL:
                    self.seg.resolve(False, frame.t)
                    res.note = ""
                elif label is not None and conf >= self.cfg["min_confidence"]:
                    self.seg.resolve(True, frame.t)
                    res.commit = label
                else:
                    self.seg.resolve(False, frame.t)
                    res.note = f"Low confidence ({label}, {conf:.2f}); ignored."
        res.segment_active, res.segment_frames = self.seg.active, len(self.seg.clip)
        return res
