"""Alphabet mode: static letters (classifier + static segmenter) and the dynamic
letters J and Z (fingertip trajectory -> stroke DFA)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

import numpy as np

from automata.dfa import DFA
from core.types import HandFrame
from detection.features import palm_size, select_hand
from .labels import DYNAMIC_LETTERS, IDLE_LABEL
from .segmentation import StaticGestureSegmenter
from .trajectory import TrajectoryLetterRecognizer


@dataclass
class AlphabetResult:
    label: Optional[str] = None          # per-frame static prediction (for display)
    confidence: float = 0.0
    commit: Optional[str] = None         # committed letter (static or dynamic)
    note: str = ""
    tracing: bool = False
    strokes: Optional[List[str]] = None  # last stroke sequence analysed


class AlphabetRecognizer:
    def __init__(self, settings: Dict, static_model, lifecycle: Optional[DFA] = None) -> None:
        self.cfg = settings["static_segmentation"]
        self.tcfg = settings["trajectory"]
        self.letters_cfg = settings["dynamic_letters"]
        self.dominant = settings["signer"]["dominant_hand"]
        self.model = static_model
        self.seg = StaticGestureSegmenter(self.cfg, lifecycle)
        self.traj = TrajectoryLetterRecognizer(list(self.letters_cfg), self.tcfg["min_stroke_palms"],
                                               self.tcfg["smooth_window"])
        self.reset()

    def reset(self) -> None:
        self.seg.reset()
        self.recent: Deque[Optional[str]] = deque(maxlen=6)
        self._stop_trace()
        self.suppress_until = -1e9
        self.last_strokes: Optional[List[str]] = None
        self._pose: Optional[str] = None

    def _stop_trace(self) -> None:
        self.tracing = False
        self.paths: Dict[str, List[List[float]]] = {L: [] for L in self.letters_cfg}
        self.labels: List[Optional[str]] = []
        self.sizes: List[float] = []
        self.t_start = 0.0
        self.still_since: Optional[float] = None
        self.absent_since: Optional[float] = None

    # ---------------------------------------------------------------- trace
    def _trace(self, frame: HandFrame, hand, speed: float, label: Optional[str]) -> Optional[str]:
        t, c = frame.t, self.tcfg
        if not self.tracing:
            if hand is None or speed < c["start_speed"]:
                return None
            if self.model is not None and c["require_handshape"]:
                starts = {h for v in self.letters_cfg.values() for h in v["start_handshapes"]}
                if not (set(self.recent) & starts):
                    return None
            self.tracing, self.t_start = True, t
            self.labels = list(self.recent)
        if hand is not None:
            self.absent_since = None
            for L, v in self.letters_cfg.items():
                x, y, _z = hand.landmarks[v["tip"]]
                self.paths[L].append([x * c["aspect_ratio"], y])
            self.sizes.append(palm_size(hand.landmarks))
            self.labels.append(label)
            if speed < c["start_speed"] * 0.5:
                self.still_since = self.still_since if self.still_since is not None else t
            else:
                self.still_since = None
        elif self.absent_since is None:
            self.absent_since = t
        ended = ((self.still_since is not None and t - self.still_since >= c["end_still_s"]) or
                 (self.absent_since is not None and t - self.absent_since >= c["end_gap_s"]) or
                 (t - self.t_start >= c["max_length_s"]))
        if not ended:
            return None
        return self._analyse()

    def _analyse(self) -> Optional[str]:
        self._pose = None
        c = self.tcfg
        try:
            if len(self.sizes) < c["min_points"]:
                return None
            scale = float(np.mean(self.sizes))
            mirror = self.dominant == "Left"
            head = [x for x in self.labels[:10] if x is not None]
            result = None
            for L, v in self.letters_cfg.items():
                strokes = self.traj.symbols(np.array(self.paths[L]) / scale, mirror)
                self.last_strokes = strokes
                if self.model is not None and c["require_handshape"]:
                    if not head or max(set(head), key=head.count) not in v["start_handshapes"]:
                        continue
                if self.traj.dfas[L].accepts(strokes):
                    result = L
                    self._pose = max(set(head), key=head.count) if head else None
                    break
            return result
        finally:
            self._stop_trace()

    # -------------------------------------------------------------- process
    def process(self, frame: HandFrame, speed: float) -> AlphabetResult:
        hand = select_hand(frame, self.dominant)
        label, conf = None, 0.0
        if hand is not None and self.model is not None:
            label, conf = self.model.predict_hand(hand)
            if label in DYNAMIC_LETTERS or label == IDLE_LABEL:
                label = None
        self.recent.append(label)
        res = AlphabetResult(label=label, confidence=conf)
        dyn = self._trace(frame, hand, speed, label)
        sc = self.seg.update(frame.t, hand is not None, label, conf, speed) if self.model is not None else None
        res.tracing, res.strokes = self.tracing, self.last_strokes
        if dyn:
            res.commit = dyn
            self.suppress_until = frame.t + self.cfg["cooldown_s"]
            if self.model is not None:
                self.seg.force_commit(self._pose, frame.t)
        elif sc and frame.t >= self.suppress_until and not self.tracing:
            res.commit = sc.label
        if self.model is None:
            res.note = "Static model not trained: only J/Z stroke analysis is available."
        return res
