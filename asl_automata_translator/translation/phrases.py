"""Phrase matcher: sequence buffer + prefix matching on a DFA that was built from an
NFA by subset construction; completion/translation through a phrase FST.

These are LIMITED PREDEFINED PATTERNS (config/phrases.json), not ASL grammar."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from automata.models import END, build_phrase_dfa, build_phrase_fst


@dataclass
class PhraseEvent:
    kind: str                        # progress | complete | discard | ignored
    message: str
    phrase_id: Optional[str] = None
    gloss: List[str] = field(default_factory=list)
    english: str = ""


class PhraseMatcher:
    def __init__(self, phrases: Sequence[dict], timeout_s: float = 3.0) -> None:
        self.phrases = {p["id"]: p for p in phrases}
        self.subset, self.nfa = build_phrase_dfa(phrases)
        self.dfa = self.subset.dfa
        self.fst = build_phrase_fst(phrases)
        self.timeout_s = timeout_s
        self.buffer: List[str] = []
        self.last_t: Optional[float] = None

    # --------------------------------------------------------------- info
    def _ids(self, state: str, accepting_only: bool = False) -> List[str]:
        subset = self.subset.state_map.get(state, frozenset())
        return sorted({s.split(":")[0] for s in subset
                       if ":" in s and (not accepting_only or s in self.nfa.accepting)})

    @property
    def candidates(self) -> List[str]:
        return self._ids(self.dfa.state) if self.buffer else []

    def reset(self) -> None:
        self.dfa.reset(); self.fst.reset()
        self.buffer, self.last_t = [], None

    # ------------------------------------------------------------ running
    def feed(self, token: str, t: float) -> List[PhraseEvent]:
        events: List[PhraseEvent] = []
        res = self.dfa.step(token, now=t)
        if not res.valid and self.buffer:           # recovery: drop partial phrase, retry token
            events.append(PhraseEvent("discard", f"Discarded partial phrase: {' '.join(self.buffer)}"))
            self.reset()
            res = self.dfa.step(token, now=t)
        if not res.valid:
            return events + [PhraseEvent("ignored", f"{token} does not start any known phrase")]
        self.buffer.append(token)
        self.last_t = t
        done = self._ids(self.dfa.state, accepting_only=True)
        if done and not self.dfa.has_outgoing(self.dfa.state):
            return events + [self._complete()]
        note = " (accepting; waiting for timeout/finish)" if done else ""
        return events + [PhraseEvent("progress", f"{' '.join(self.buffer)} ... {self.candidates}{note}")]

    def _complete(self) -> PhraseEvent:
        gloss = list(self.buffer)
        self.fst.reset()
        for tok in gloss:
            self.fst.step(tok)
        english = self.fst.step(END).output
        pid = self._ids(self.dfa.state, accepting_only=True)[0]
        self.reset()
        return PhraseEvent("complete", f"{' '.join(gloss)} -> {english}", pid, gloss, english)

    def finish(self) -> List[PhraseEvent]:
        if not self.buffer:
            return []
        if self._ids(self.dfa.state, accepting_only=True):
            return [self._complete()]
        msg = f"Incomplete phrase discarded: {' '.join(self.buffer)}"
        self.reset()
        return [PhraseEvent("discard", msg)]

    def tick(self, t: float) -> List[PhraseEvent]:
        if self.buffer and self.last_t is not None and t - self.last_t >= self.timeout_s:
            return self.finish()
        return []
