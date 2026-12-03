"""Deterministic Finite Automaton.

Formal definition  M = (Q, Sigma, delta, q0, F)
  Q      states                    -> ``states``
  Sigma  input alphabet            -> ``alphabet``
  delta  Q x Sigma -> Q (partial)  -> ``transitions[(state, symbol)]``
  q0     initial state             -> ``start``
  F      accepting states          -> ``accepting``

A *missing* transition means "reject". What the machine does next is the
``on_invalid`` recovery policy:
  ignore : stay in the current state, report the symbol as invalid (default)
  reset  : go back to the start state
  retry  : go back to the start state and try the symbol once from there
  trap   : enter an absorbing REJECT state until reset() is called
"""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from .dot import build_dot, compress_symbols, merge_edges

log = logging.getLogger("automata.dfa")
TRAP_STATE = "REJECT"
POLICIES = ("ignore", "reset", "retry", "trap")


@dataclass(frozen=True)
class StepResult:
    state: str
    valid: bool            # True if a transition existed (possibly after recovery)
    recovered: bool = False
    note: str = ""


class DFA:
    def __init__(self, states: Iterable[str], alphabet: Iterable[str],
                 transitions: Dict[Tuple[str, str], str], start: str, accepting: Iterable[str],
                 name: str = "DFA", on_invalid: str = "ignore", timeout_s: Optional[float] = None,
                 debug: bool = False, clock: Callable[[], float] = time.monotonic,
                 universe_label: str = "any symbol") -> None:
        if on_invalid not in POLICIES:
            raise ValueError(f"on_invalid must be one of {POLICIES}")
        self.name = name
        self.states: List[str] = list(dict.fromkeys(states))
        self.alphabet: List[str] = list(dict.fromkeys(alphabet))
        self.transitions = dict(transitions)
        self.start = start
        self.accepting = set(accepting)
        self.on_invalid = on_invalid
        self.timeout_s = timeout_s
        self.debug = debug
        self.universe_label = universe_label
        self._clock = clock
        if on_invalid == "trap" and TRAP_STATE not in self.states:
            self.states.append(TRAP_STATE)
        self._validate()
        self._state = start
        self._last_input: Optional[float] = None
        self.history: Deque[Tuple[str, str, str, bool]] = deque(maxlen=200)

    # ------------------------------------------------------------ validation
    def _validate(self) -> None:
        sset, aset = set(self.states), set(self.alphabet)
        if self.start not in sset:
            raise ValueError(f"start state {self.start!r} not in Q")
        if not self.accepting <= sset:
            raise ValueError("accepting states must be a subset of Q")
        for (s, a), t in self.transitions.items():
            if s not in sset or t not in sset:
                raise ValueError(f"transition ({s!r},{a!r})->{t!r} uses an unknown state")
            if a not in aset:
                raise ValueError(f"transition symbol {a!r} not in alphabet")

    # --------------------------------------------------------------- running
    @property
    def state(self) -> str:
        return self._state

    @property
    def is_accepting(self) -> bool:
        return self._state in self.accepting

    @property
    def is_trapped(self) -> bool:
        return self._state == TRAP_STATE

    def reset(self) -> None:
        self._state = self.start
        self._last_input = None
        if self.debug:
            log.debug("[%s] reset -> %s", self.name, self.start)

    def step(self, symbol: str, now: Optional[float] = None) -> StepResult:
        now = self._clock() if now is None else now
        self._last_input = now
        prev = self._state
        nxt = self.transitions.get((prev, symbol))
        if nxt is not None:
            self._state = nxt
            self.history.append((symbol, prev, nxt, True))
            if self.debug:
                log.debug("[%s] %s --%s--> %s", self.name, prev, symbol, nxt)
            return StepResult(nxt, True)
        reason = "unknown symbol" if symbol not in self.alphabet else "no transition"
        note = f"{reason} {symbol!r} in state {prev}"
        recovered = False
        valid = False
        if self.on_invalid == "reset":
            self._state = self.start
        elif self.on_invalid == "retry":
            self._state = self.start
            again = self.transitions.get((self.start, symbol))
            if again is not None:
                self._state, valid, recovered = again, True, True
                note += " (recovered from start)"
        elif self.on_invalid == "trap":
            self._state = TRAP_STATE
        self.history.append((symbol, prev, self._state, valid))
        if self.debug:
            log.debug("[%s] INVALID %s", self.name, note)
        return StepResult(self._state, valid, recovered, note)

    def tick(self, now: Optional[float] = None) -> bool:
        """Timeout handling: reset if idle too long outside the start state."""
        if self.timeout_s is None or self._last_input is None or self._state == self.start:
            return False
        now = self._clock() if now is None else now
        if now - self._last_input > self.timeout_s:
            self.reset()
            return True
        return False

    # -------------------------------------------------------- pure analysis
    def accepts(self, symbols: Sequence[str]) -> bool:
        s = self.start
        for sym in symbols:
            s = self.transitions.get((s, sym))
            if s is None:
                return False
        return s in self.accepting

    def run(self, symbols: Sequence[str]) -> List[str]:
        """State trace q0, q1, ... (stops at the first missing transition)."""
        s, trace = self.start, [self.start]
        for sym in symbols:
            s = self.transitions.get((s, sym))
            if s is None:
                break
            trace.append(s)
        return trace

    def has_outgoing(self, state: str) -> bool:
        return any(s == state for (s, _a) in self.transitions)

    # ------------------------------------------------------------ reporting
    def transition_table(self) -> List[Tuple[str, str, str]]:
        order = {s: i for i, s in enumerate(self.states)}
        return sorted(((s, a, t) for (s, a), t in self.transitions.items()),
                      key=lambda r: (order[r[0]], r[1]))

    def format_table(self) -> str:
        groups = merge_edges(self.transition_table())
        rows = [(s, compress_symbols(v, self.alphabet, self.universe_label), d)
                for (s, d), v in groups.items()]
        order = {s: i for i, s in enumerate(self.states)}
        rows.sort(key=lambda r: (order[r[0]], order[r[2]]))
        w0 = max([len(r[0]) for r in rows] + [5])
        w1 = max([len(r[1]) for r in rows] + [6])
        out = [f"{self.name}: start={self.start}  accepting={sorted(self.accepting)}",
               f"{'state':<{w0}} | {'symbol':<{w1}} | next", "-" * (w0 + w1 + 12)]
        out += [f"{s:<{w0}} | {a:<{w1}} | {d}" for s, a, d in rows]
        return "\n".join(out)

    def edge_list(self) -> List[Tuple[str, str, str]]:
        groups = merge_edges(self.transition_table())
        return [(s, d, compress_symbols(v, self.alphabet, self.universe_label)) for (s, d), v in groups.items()]

    def to_dot(self, highlight: Optional[Iterable[str]] = None) -> str:
        hl = [self._state] if highlight is None else list(highlight)
        hidden = [TRAP_STATE] if TRAP_STATE in self.states else []
        return build_dot(self.name, self.states, self.start, self.accepting, self.edge_list(), hl, hidden)
