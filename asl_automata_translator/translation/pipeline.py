"""TranslationPipeline: HandFrame -> recognition -> automata -> text.

Layers (kept separate): detection (outside) | recognition (classifier + segmentation)
| automata/translation (symbols only, no vision) | GUI (outside, reads snapshot())."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

from automata.models import (END, SPACE, build_gesture_lifecycle_dfa, build_trajectory_recognizers)
from core.types import HandFrame
from detection.features import wrist_speed
from recognition.alphabet import AlphabetRecognizer
from recognition.sign import SignRecognizer
from .fingerspelling import FingerspellingTranslator
from .phrases import PhraseMatcher
from .vocabulary import VocabularyTranslator

MODES = ("alphabet", "vocabulary", "phrase")


@dataclass
class PipelineUpdate:
    t: float
    mode: str
    hand_present: bool
    speed: float = 0.0
    label: Optional[str] = None
    confidence: float = 0.0
    commit: Optional[str] = None
    messages: List[str] = field(default_factory=list)


class TranslationPipeline:
    def __init__(self, settings: Dict, vocabulary: List[Dict], phrases: List[Dict],
                 static_model=None, dynamic_model=None) -> None:
        self.settings = settings
        self.lock = threading.RLock()
        self.mode = "alphabet"
        self.static_model, self.dynamic_model = static_model, dynamic_model
        self.life_static = build_gesture_lifecycle_dfa("Gesture lifecycle DFA (letters)")
        self.life_dynamic = build_gesture_lifecycle_dfa("Gesture lifecycle DFA (signs)")
        self.alpha = AlphabetRecognizer(settings, static_model, self.life_static)
        self.sign = SignRecognizer(settings, dynamic_model, self.life_dynamic)
        words = [v["english"] for v in vocabulary]
        words += [w for p in phrases for w in p["english"].replace("?", "").replace(".", "").replace(",", "").split()]
        self.finger = FingerspellingTranslator(words)
        self.vocab_tr = VocabularyTranslator(vocabulary)
        self.phrase = PhraseMatcher(phrases, settings["phrases"]["timeout_s"])
        self.trajectory = build_trajectory_recognizers(list(settings["dynamic_letters"]))
        self.history: List[Dict] = []
        self.phrase_output: List[str] = []
        self.phrase_gloss: List[str] = []
        self.symbol_log: Deque[str] = deque(maxlen=40)
        self.messages: Deque[str] = deque(maxlen=60)
        self.last_label: Optional[str] = None
        self.last_conf = 0.0
        self.last_commit: Optional[str] = None
        self._prev: Optional[HandFrame] = None
        self._speed = 0.0
        self._last_letter_t: Optional[float] = None
        self._warned: set = set()

    # ------------------------------------------------------------ control
    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(mode)
        with self.lock:
            self.mode = mode
            self.alpha.reset(); self.sign.reset(); self.phrase.reset()
            self._warned.clear()
            self._msg(f"Mode: {mode}")

    def _msg(self, text: str) -> None:
        self.messages.append(f"{time.strftime('%H:%M:%S')}  {text}")

    def _hist(self, mode: str, gloss: str, english: str) -> None:
        self.history.append({"time": time.strftime("%H:%M:%S"), "mode": mode, "gloss": gloss, "english": english})

    def reset_all(self) -> None:
        with self.lock:
            self.alpha.reset(); self.sign.reset(); self.phrase.reset()
            self.finger.reset(); self.vocab_tr.reset()
            self.phrase_output, self.phrase_gloss = [], []
            self.symbol_log.clear()
            self.last_label, self.last_commit = None, None
            self._msg("Reset: automata and buffers cleared")

    def clear_history(self) -> None:
        with self.lock:
            self.history.clear()

    def finish_sentence(self) -> None:
        with self.lock:
            if self.mode == "alphabet":
                if self.finger.in_word:
                    self.finger.finish_word()
                text = self.finger.text.strip()
                if text:
                    self._hist("fingerspelling", "-".join(x for x in self.finger.symbols if x.isalpha()), text)
                self.finger.reset()
            elif self.mode == "vocabulary":
                gloss = " ".join(self.vocab_tr.gloss)
                text = self.vocab_tr.finish()
                if gloss:
                    self._hist("vocabulary (word-by-word)", gloss, text + ".")
                self.vocab_tr.reset()
            else:
                for ev in self.phrase.finish():
                    self._phrase_event(ev)
                if self.phrase_output:
                    self._msg("Sentence finished")
                self.phrase_output, self.phrase_gloss = [], []

    # ------------------------------------------------- manual symbol input
    def add_space(self) -> None:
        with self.lock:
            self._letter_symbol(SPACE)

    def finish_word(self) -> None:
        with self.lock:
            self._letter_symbol(END)

    def backspace(self) -> None:
        with self.lock:
            self.finger.backspace()

    def feed_letter(self, letter: str) -> None:
        """Inject a recognised letter (used by recognisers, GUI keyboard test and tests)."""
        with self.lock:
            self._letter_symbol(letter)

    def feed_sign(self, token: str, t: float = 0.0) -> None:
        with self.lock:
            self._on_sign(token, t)

    # ----------------------------------------------------------- internals
    def _letter_symbol(self, sym: str) -> None:
        r = self.finger.feed(sym)
        self.symbol_log.append(sym.strip("<>"))
        if not r.ok:
            self._msg(r.message)

    def _phrase_event(self, ev) -> None:
        if ev.kind == "complete":
            self.phrase_output.append(ev.english)
            self.phrase_gloss += ev.gloss
            self._hist("phrase (predefined pattern)", " ".join(ev.gloss), ev.english)
        self._msg(ev.message)

    def _on_sign(self, token: str, t: float) -> None:
        self.symbol_log.append(token)
        if self.mode == "vocabulary":
            r = self.vocab_tr.feed(token)
            if not r.ok:
                self._msg(r.message)
        else:
            for ev in self.phrase.feed(token, t):
                self._phrase_event(ev)

    def process(self, frame: HandFrame) -> PipelineUpdate:
        with self.lock:
            raw = wrist_speed(self._prev, frame)
            self._speed = 0.5 * self._speed + 0.5 * raw if self._prev is not None else 0.0
            self._prev = frame
            upd = PipelineUpdate(frame.t, self.mode, bool(frame.hands), self._speed)
            if self.mode == "alphabet":
                r = self.alpha.process(frame, self._speed)
                upd.label, upd.confidence, upd.commit = r.label, r.confidence, r.commit
                if r.note and "alpha_model" not in self._warned:
                    self._warned.add("alpha_model"); self._msg(r.note)
                if r.commit:
                    self._letter_symbol(r.commit)
                    self._last_letter_t = frame.t
                wait = self.settings["fingerspelling"]["auto_finish_word_s"]
                if wait and self.finger.in_word and self._last_letter_t and frame.t - self._last_letter_t > wait:
                    self._letter_symbol(END)
            else:
                r = self.sign.process(frame, self._speed)
                upd.confidence, upd.commit = r.confidence, r.commit
                upd.label = f"(recording {r.segment_frames} frames)" if r.segment_active else None
                if r.note:
                    self._msg(r.note)
                if r.commit:
                    self._on_sign(r.commit, frame.t)
                if self.mode == "phrase":
                    for ev in self.phrase.tick(frame.t):
                        self._phrase_event(ev)
            if upd.commit:
                self.last_commit = upd.commit
            self.last_label, self.last_conf = upd.label, upd.confidence
            return upd

    # ------------------------------------------------------ views for GUI
    def automata_states(self) -> Dict[str, str]:
        with self.lock:
            if self.mode == "alphabet":
                life = self.life_static
                d = {life.name: life.state,
                     "Fingerspelling DFA": self.finger.dfa.state,
                     "Fingerspelling FST": self.finger.fst.state,
                     "Dictionary DFA": f"{self.finger.dictionary.state} {self.finger.word_status}".strip()}
                return d
            if self.mode == "vocabulary":
                return {self.life_dynamic.name: self.life_dynamic.state,
                        "Sentence DFA": self.vocab_tr.dfa.state, "Gloss FST": self.vocab_tr.fst.state}
            return {self.life_dynamic.name: self.life_dynamic.state,
                    "Phrase DFA": f"{self.phrase.dfa.state}  candidates={self.phrase.candidates}",
                    "Phrase FST": self.phrase.fst.state}

    def automaton(self, name: str):
        """(object, highlight set) for the diagram viewer."""
        with self.lock:
            table = {
                self.life_static.name: (self.life_static, [self.life_static.state]),
                self.life_dynamic.name: (self.life_dynamic, [self.life_dynamic.state]),
                "Fingerspelling DFA": (self.finger.dfa, [self.finger.dfa.state]),
                "Fingerspelling FST": (self.finger.fst, [self.finger.fst.state]),
                "Sentence DFA": (self.vocab_tr.dfa, [self.vocab_tr.dfa.state]),
                "Gloss FST": (self.vocab_tr.fst, [self.vocab_tr.fst.state]),
                "Phrase DFA": (self.phrase.dfa, [self.phrase.dfa.state]),
                "Phrase FST": (self.phrase.fst, [self.phrase.fst.state]),
            }
            for L, r in self.trajectory.items():
                table[f"{L} stroke DFA"] = (r.dfa, [r.dfa.state])
            return table[name]

    def automaton_names(self) -> List[str]:
        return [self.life_static.name, self.life_dynamic.name, "Fingerspelling DFA", "Fingerspelling FST",
                "Sentence DFA", "Gloss FST", "Phrase DFA", "Phrase FST"] + [f"{L} stroke DFA" for L in self.trajectory]

    def snapshot(self) -> Dict:
        with self.lock:
            return {
                "mode": self.mode,
                "label": self.last_label, "confidence": self.last_conf, "last_commit": self.last_commit,
                "automata": self.automata_states(),
                "symbols": list(self.symbol_log),
                "finger_text": self.finger.text, "finger_word": self.finger.word,
                "finger_status": self.finger.word_status,
                "vocab_gloss": " ".join(self.vocab_tr.gloss), "vocab_text": self.vocab_tr.text,
                "phrase_buffer": " ".join(self.phrase.buffer), "phrase_candidates": self.phrase.candidates,
                "phrase_gloss": " ".join(self.phrase_gloss), "phrase_english": " ".join(self.phrase_output),
                "history": list(self.history), "messages": list(self.messages),
                "models": {"static": self.static_model is not None, "dynamic": self.dynamic_model is not None},
            }
