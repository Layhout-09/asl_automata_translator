"""Gesture segmentation. Both segmenters drive the *same* lifecycle DFA
(automata.models.build_gesture_lifecycle_dfa); a symbol is emitted only when the DFA
enters COMMITTED from another state, so a held gesture produces exactly one output.
Time is taken from frame timestamps, so recorded clips replay identically offline."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

from automata.dfa import DFA
from automata.models import COMMITTED, IDLE, TRACKING, build_gesture_lifecycle_dfa
from core.types import HandFrame


@dataclass
class Commit:
    label: str
    confidence: float
    t: float


@dataclass
class Segment:
    frames: List[HandFrame]
    reason: str          # absent | still | hold | max


class StaticGestureSegmenter:
    """Per-frame labels -> one committed letter per held pose (majority vote, minimum
    duration, confidence threshold, cooldown, movement boundary, re-arm rules)."""

    def __init__(self, cfg: Dict, lifecycle: Optional[DFA] = None) -> None:
        self.cfg = cfg
        self.dfa = lifecycle or build_gesture_lifecycle_dfa()
        self.reset()

    def reset(self) -> None:
        self.dfa.reset()
        self.window: Deque = deque(maxlen=self.cfg["vote_window"])
        self.cand: Optional[str] = None
        self.cand_since = 0.0
        self.last_label: Optional[str] = None
        self.last_emit_t = -1e9
        self.missing_since: Optional[float] = None

    def force_commit(self, pose_label: Optional[str], t: float) -> None:
        """A dynamic letter (J/Z) was just recognised: mark the lifecycle as COMMITTED with the
        current pose as 'last label' so holding that pose does not emit I / D afterwards."""
        self.dfa.step("READY", now=t)
        self.last_label, self.last_emit_t, self.cand = pose_label, t, pose_label
        self.window.clear()

    def _vote(self):
        votes = [lab for lab, _c in self.window if lab is not None]
        if len(self.window) < 3 or not votes:
            return None, 0.0, 0.0
        label, n = Counter(votes).most_common(1)[0]
        conf = sum(c for lab, c in self.window if lab == label) / n
        return label, n / len(self.window), conf

    def update(self, t: float, present: bool, label: Optional[str], conf: float, speed: float) -> Optional[Commit]:
        c = self.cfg
        prev = self.dfa.state
        if not present:
            if self.missing_since is None:
                self.missing_since = t
            if t - self.missing_since >= c["missing_tolerance_s"]:
                self.window.clear()
                self.cand, self.last_label = None, None      # absence re-arms the same letter
                event = "NO_HAND"
            else:
                event = "HOLD"
        else:
            self.missing_since = None
            if speed > c["motion_threshold"]:                 # movement boundary
                self.window.clear()
                self.cand = None
                event = "REARM" if prev == COMMITTED else "CAND"
                if prev == COMMITTED:
                    self.last_label = None                    # a bounce re-arms the same letter
            else:
                self.window.append((label if label is not None and conf >= c["min_confidence"] else None, conf))
                best, ratio, mean_conf = self._vote()
                if best is not None and ratio >= c["min_vote_ratio"]:
                    if best != self.cand:
                        self.cand, self.cand_since = best, t
                else:
                    self.cand = None
                if self.cand is None:
                    event = "HOLD" if prev == COMMITTED else "CAND"
                elif prev == COMMITTED and self.cand == self.last_label:
                    event = "HOLD"                            # same pose still held: duplicate suppressed
                elif prev == COMMITTED:
                    event = "REARM"                           # different pose: start tracking it
                elif t - self.cand_since >= c["min_duration_s"] and t - self.last_emit_t >= c["cooldown_s"]:
                    event = "READY"
                else:
                    event = "CAND"
        self.dfa.step(event, now=t)
        if self.dfa.state == COMMITTED and prev != COMMITTED and self.cand is not None:
            self.last_label, self.last_emit_t = self.cand, t
            return Commit(self.cand, self._vote()[2], t)
        return None


class DynamicGestureSegmenter:
    """Hand activity -> gesture clips. A clip starts when a hand has been visible for
    `start_frames` frames (or when movement starts after a previous clip) and ends when
    the hands leave the view (`end_gap_s`), stop moving after moving (`end_still_s`),
    stay still without ever moving (`hold_s`), or the clip is too long."""

    def __init__(self, cfg: Dict, lifecycle: Optional[DFA] = None) -> None:
        self.cfg = cfg
        self.dfa = lifecycle or build_gesture_lifecycle_dfa()
        self.reset()

    def reset(self) -> None:
        self.dfa.reset()
        self.active = False
        self.armed = True
        self.clip: List[HandFrame] = []
        self.prebuf: Deque[HandFrame] = deque(maxlen=self.cfg["pre_buffer_frames"])
        self.start_count = 0
        self.moved = False
        self.still_since: Optional[float] = None
        self.absent_since: Optional[float] = None
        self.idle_absent_since: Optional[float] = None

    def _begin(self, t: float, speed: float) -> None:
        self.active = True
        self.clip = list(self.prebuf)
        self.moved = speed > self.cfg["motion_threshold"]
        self.still_since = None if self.moved else t
        self.absent_since = None
        self.dfa.step("CAND", now=t)

    def _end(self, t: float, reason: str) -> Optional[Segment]:
        clip = self.clip
        self.active, self.clip, self.start_count = False, [], 0
        self.prebuf.clear()
        self.armed = reason == "absent"
        self.idle_absent_since = t if reason == "absent" else None
        if len(clip) < 2 or clip[-1].t - clip[0].t < self.cfg["min_length_s"]:
            self.dfa.step("NO_HAND", now=t)
            return None
        return Segment(clip, reason)

    def resolve(self, accepted: bool, t: float) -> None:
        """Called by the recogniser after classifying a finished clip."""
        self.dfa.step("READY" if accepted else "NO_HAND", now=t)

    def update(self, frame: HandFrame, speed: float) -> Optional[Segment]:
        c, t, present = self.cfg, frame.t, bool(frame.hands)
        if not self.active:
            if present:
                self.idle_absent_since = None
                self.prebuf.append(frame)
                if self.armed:
                    self.start_count += 1
                    if self.start_count >= c["start_frames"]:
                        self._begin(t, speed)
                    else:
                        self.dfa.step("HOLD", now=t)
                elif speed > c["motion_threshold"]:          # new movement starts a new clip
                    self.armed = True
                    self._begin(t, speed)
                else:
                    self.dfa.step("HOLD", now=t)
            else:
                self.start_count = 0
                self.prebuf.clear()
                if self.idle_absent_since is None:
                    self.idle_absent_since = t
                if t - self.idle_absent_since >= c["rearm_gap_s"]:
                    self.armed = True
                self.dfa.step("NO_HAND", now=t)
            return None
        if present:
            self.absent_since = None
            self.clip.append(frame)
            if speed > c["motion_threshold"]:
                self.moved, self.still_since = True, None
            elif self.still_since is None:
                self.still_since = t
            reason = None
            if t - self.clip[0].t >= c["max_length_s"]:
                reason = "max"
            elif self.moved and self.still_since is not None and t - self.still_since >= c["end_still_s"]:
                reason = "still"
            elif not self.moved and self.still_since is not None and t - self.still_since >= c["hold_s"]:
                reason = "hold"
            if reason:
                return self._end(t, reason)
            self.dfa.step("CAND", now=t)
            return None
        if self.absent_since is None:
            self.absent_since = t
        if t - self.absent_since >= c["end_gap_s"]:
            return self._end(t, "absent")
        return None
