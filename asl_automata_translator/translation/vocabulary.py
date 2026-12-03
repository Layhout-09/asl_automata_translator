"""Vocabulary translator = sentence DFA + gloss FST (word-by-word, not grammatical)."""
from __future__ import annotations

from typing import List, Sequence

from automata.models import END, build_gloss_fst, build_sentence_dfa
from .fingerspelling import FeedResult


class VocabularyTranslator:
    def __init__(self, vocab: Sequence[dict]) -> None:
        self.vocab = {v["id"]: v for v in vocab}
        self.dfa = build_sentence_dfa(list(self.vocab))
        self.fst = build_gloss_fst(vocab)
        self.gloss: List[str] = []
        self.text = ""

    def reset(self) -> None:
        self.dfa.reset(); self.fst.reset()
        self.gloss, self.text = [], ""

    def feed(self, token: str) -> FeedResult:
        res = self.dfa.step(token)
        if not res.valid:
            return FeedResult(False, f"Ignored {token}: {res.note}")
        self.text += self.fst.step(token).output
        self.gloss.append(token)
        return FeedResult(True)

    def finish(self) -> str:
        """Close the sentence (<END>) and return the English text."""
        if self.gloss and self.dfa.step(END).valid:
            self.fst.step(END)
        return self.text
