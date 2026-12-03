"""Fingerspelling translator = DFA (validate) + FST (translate) + trie DFA (dictionary)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from automata.dfa import TRAP_STATE
from automata.models import (END, SPACE, build_dictionary_dfa, build_fingerspelling_dfa,
                             build_fingerspelling_fst)


@dataclass
class FeedResult:
    ok: bool
    message: str = ""


class FingerspellingTranslator:
    def __init__(self, words: Iterable[str] = ()) -> None:
        self.dfa = build_fingerspelling_dfa()
        self.fst = build_fingerspelling_fst()
        self.dictionary = build_dictionary_dfa(words)
        self.symbols: List[str] = []
        self.text = ""
        self.word = ""

    def reset(self) -> None:
        self.dfa.reset(); self.fst.reset(); self.dictionary.reset()
        self.symbols, self.text, self.word = [], "", ""

    @property
    def in_word(self) -> bool:
        return self.dfa.state == "F1"

    @property
    def word_status(self) -> str:
        if not self.word:
            return ""
        if self.dictionary.state == TRAP_STATE:
            return "not in dictionary"
        return "known word" if self.dictionary.is_accepting else "prefix of a known word"

    def feed(self, symbol: str) -> FeedResult:
        res = self.dfa.step(symbol)             # 1. DFA validates the symbol sequence
        if not res.valid:
            return FeedResult(False, f"Ignored {symbol}: {res.note}")
        out = self.fst.step(symbol)             # 2. FST produces the English text
        self.text += out.output
        self.symbols.append(symbol)
        if symbol in (SPACE, END):
            self.word = ""
            self.dictionary.reset()
        else:
            self.word += symbol
            self.dictionary.step(symbol)
        return FeedResult(True)

    def add_space(self) -> FeedResult:
        return self.feed(SPACE)

    def finish_word(self) -> FeedResult:
        return self.feed(END)

    def backspace(self) -> None:
        old = self.symbols[:-1]
        self.reset()
        for s in old:
            self.feed(s)
