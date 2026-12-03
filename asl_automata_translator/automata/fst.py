"""Finite State Transducer (Mealy-style, deterministic / sequential).

T = (Q, Sigma, Gamma, delta, q0, F)
  delta : Q x Sigma -> Q x Gamma*     (next state AND an output string)
The output of a whole input is the concatenation of the per-transition outputs.
An empty output string is epsilon. The FST knows nothing about images or
classifiers: it only maps *symbols* to *text*.
"""
from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .dot import build_dot, compress_symbols, esc

log = logging.getLogger("automata.fst")
SPACE_MARK = "·"


@dataclass(frozen=True)
class FSTStep:
    state: str
    output: str
    valid: bool
    recovered: bool = False
    note: str = ""


def show_out(out: str) -> str:
    return "ε" if out == "" else out.replace(" ", SPACE_MARK)


class FST:
    def __init__(self, states: Iterable[str], input_alphabet: Iterable[str],
                 transitions: Dict[Tuple[str, str], Tuple[str, str]], start: str,
                 accepting: Iterable[str], name: str = "FST", on_invalid: str = "ignore",
                 timeout_s: Optional[float] = None, debug: bool = False,
                 clock: Callable[[], float] = time.monotonic, universe_label: str = "any symbol",
                 max_label_lines: int = 12) -> None:
        if on_invalid not in ("ignore", "reset", "retry"):
            raise ValueError("on_invalid must be ignore, reset or retry")
        self.name = name
        self.states = list(dict.fromkeys(states))
        self.alphabet = list(dict.fromkeys(input_alphabet))
        self.transitions = dict(transitions)
        self.start = start
        self.accepting = set(accepting)
        self.on_invalid, self.timeout_s, self.debug = on_invalid, timeout_s, debug
        self.universe_label, self.max_label_lines = universe_label, max_label_lines
        self._clock = clock
        sset = set(self.states)
        if start not in sset or not self.accepting <= sset:
            raise ValueError("start/accepting states must belong to Q")
        for (s, a), (t, _o) in self.transitions.items():
            if s not in sset or t not in sset or a not in set(self.alphabet):
                raise ValueError(f"bad transition ({s!r},{a!r})")
        self._state = start
        self._last_input: Optional[float] = None

    @property
    def output_alphabet(self) -> List[str]:
        return sorted({o for _t, o in self.transitions.values() if o})

    @property
    def state(self) -> str:
        return self._state

    @property
    def is_accepting(self) -> bool:
        return self._state in self.accepting

    def reset(self) -> None:
        self._state = self.start
        self._last_input = None

    def step(self, symbol: str, now: Optional[float] = None) -> FSTStep:
        now = self._clock() if now is None else now
        self._last_input = now
        prev = self._state
        hit = self.transitions.get((prev, symbol))
        if hit is not None:
            self._state, out = hit
            if self.debug:
                log.debug("[%s] %s --%s/%s--> %s", self.name, prev, symbol, show_out(out), self._state)
            return FSTStep(self._state, out, True)
        note = f"no transition for {symbol!r} in state {prev}"
        if self.on_invalid in ("reset", "retry"):
            self._state = self.start
            if self.on_invalid == "retry":
                again = self.transitions.get((self.start, symbol))
                if again is not None:
                    self._state, out = again
                    return FSTStep(self._state, out, True, True, note + " (recovered)")
        return FSTStep(self._state, "", False, False, note)

    def tick(self, now: Optional[float] = None) -> bool:
        if self.timeout_s is None or self._last_input is None or self._state == self.start:
            return False
        now = self._clock() if now is None else now
        if now - self._last_input > self.timeout_s:
            self.reset()
            return True
        return False

    def transduce(self, symbols: Sequence[str]) -> Tuple[str, bool]:
        """Pure: (output, accepted). Stops at the first invalid symbol (accepted=False)."""
        s, out = self.start, []
        for sym in symbols:
            hit = self.transitions.get((s, sym))
            if hit is None:
                return "".join(out), False
            s, o = hit
            out.append(o)
        return "".join(out), s in self.accepting

    def accepts_input(self, symbols: Sequence[str]) -> bool:
        return self.transduce(symbols)[1]

    # ----------------------------------------------------------- reporting
    def transition_table(self) -> List[Tuple[str, str, str, str]]:
        order = {s: i for i, s in enumerate(self.states)}
        return sorted(((s, a, t, o) for (s, a), (t, o) in self.transitions.items()),
                      key=lambda r: (order[r[0]], r[1]))

    def format_table(self) -> str:
        rows = self.transition_table()
        out = [f"{self.name}: start={self.start} accepting={sorted(self.accepting)}  ({SPACE_MARK} = space, ε = no output)",
               f"{'state':<18} | {'input':<14} | {'next':<18} | output", "-" * 70]
        out += [f"{s:<18} | {a:<14} | {t:<18} | {show_out(o)}" for s, a, t, o in rows]
        return "\n".join(out)

    def edge_list(self) -> List[Tuple[str, str, str]]:
        grouped: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(list)
        for (s, a), (t, o) in self.transitions.items():
            grouped[(s, t)].append((a, o))
        edges = []
        for (s, t), items in grouped.items():
            echo = [a for a, o in items if o == a]
            spaced = [a for a, o in items if o == " " + a and a != o]
            rest = [(a, o) for a, o in items if o != a and o != " " + a]
            lines: List[str] = []
            if len(echo) >= 4:
                lines.append(f"{compress_symbols(echo)} / same letter")
            else:
                rest += [(a, a) for a in echo]
            if len(spaced) >= 4:
                lines.append(f"{compress_symbols(spaced)} / {SPACE_MARK}+same letter")
            else:
                rest += [(a, " " + a) for a in spaced]
            rest.sort()
            lines += [f"{a} / {show_out(o)}" for a, o in rest[: self.max_label_lines]]
            if len(rest) > self.max_label_lines:
                lines.append(f"... +{len(rest) - self.max_label_lines} more (see transition table)")
            edges.append((s, t, "\n".join(lines)))
        return edges

    def to_dot(self, highlight: Optional[Iterable[str]] = None) -> str:
        hl = [self._state] if highlight is None else list(highlight)
        return build_dot(self.name, self.states, self.start, self.accepting, self.edge_list(), hl)
