"""Nondeterministic Finite Automaton with epsilon transitions.

N = (Q, Sigma, delta, q0, F) with delta : Q x (Sigma + {eps}) -> P(Q).
The *set* of currently active states is tracked; a symbol is accepted when at
least one active state has a move on it.
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .dot import build_dot, compress_symbols, merge_edges
from .dfa import StepResult

log = logging.getLogger("automata.nfa")
EPSILON = "ε"


class NFA:
    def __init__(self, states: Iterable[str], alphabet: Iterable[str],
                 transitions: Dict[Tuple[str, str], Iterable[str]], start: str,
                 accepting: Iterable[str], name: str = "NFA", on_invalid: str = "ignore",
                 timeout_s: Optional[float] = None, debug: bool = False,
                 clock: Callable[[], float] = time.monotonic, universe_label: str = "any symbol") -> None:
        if on_invalid not in ("ignore", "reset", "retry"):
            raise ValueError("on_invalid must be ignore, reset or retry")
        self.name = name
        self.states = list(dict.fromkeys(states))
        self.alphabet = [a for a in dict.fromkeys(alphabet) if a != EPSILON]
        self.transitions: Dict[Tuple[str, str], FrozenSet[str]] = {k: frozenset(v) for k, v in transitions.items()}
        self.start = start
        self.accepting = set(accepting)
        self.on_invalid, self.timeout_s, self.debug = on_invalid, timeout_s, debug
        self.universe_label = universe_label
        self._clock = clock
        sset = set(self.states)
        if start not in sset or not self.accepting <= sset:
            raise ValueError("start/accepting states must belong to Q")
        for (s, a), targets in self.transitions.items():
            if s not in sset or not set(targets) <= sset:
                raise ValueError(f"transition ({s!r},{a!r}) uses an unknown state")
            if a != EPSILON and a not in self.alphabet:
                raise ValueError(f"symbol {a!r} not in alphabet")
        self._current: FrozenSet[str] = self.epsilon_closure({start})
        self._last_input: Optional[float] = None

    # ------------------------------------------------------------ core ops
    def epsilon_closure(self, states: Iterable[str]) -> FrozenSet[str]:
        closure: Set[str] = set(states)
        stack = list(closure)
        while stack:
            s = stack.pop()
            for t in self.transitions.get((s, EPSILON), ()):
                if t not in closure:
                    closure.add(t)
                    stack.append(t)
        return frozenset(closure)

    def move(self, states: Iterable[str], symbol: str) -> FrozenSet[str]:
        out: Set[str] = set()
        for s in states:
            out |= self.transitions.get((s, symbol), frozenset())
        return frozenset(out)

    def accepts(self, symbols: Sequence[str]) -> bool:
        cur = self.epsilon_closure({self.start})
        for sym in symbols:
            cur = self.epsilon_closure(self.move(cur, sym))
            if not cur:
                return False
        return bool(cur & self.accepting)

    def trace(self, symbols: Sequence[str]) -> List[FrozenSet[str]]:
        cur = self.epsilon_closure({self.start})
        out = [cur]
        for sym in symbols:
            cur = self.epsilon_closure(self.move(cur, sym))
            out.append(cur)
            if not cur:
                break
        return out

    # ------------------------------------------------------------- running
    @property
    def current_states(self) -> FrozenSet[str]:
        return self._current

    @property
    def is_accepting(self) -> bool:
        return bool(self._current & self.accepting)

    def reset(self) -> None:
        self._current = self.epsilon_closure({self.start})
        self._last_input = None

    def step(self, symbol: str, now: Optional[float] = None) -> StepResult:
        now = self._clock() if now is None else now
        self._last_input = now
        nxt = self.epsilon_closure(self.move(self._current, symbol)) if symbol in self.alphabet else frozenset()
        label = "{" + ",".join(sorted(self._current)) + "}"
        if nxt:
            if self.debug:
                log.debug("[%s] %s --%s--> %s", self.name, label, symbol, sorted(nxt))
            self._current = nxt
            return StepResult("{" + ",".join(sorted(nxt)) + "}", True)
        note = f"no move on {symbol!r} from {label}"
        recovered = False
        if self.on_invalid in ("reset", "retry"):
            self._current = self.epsilon_closure({self.start})
            if self.on_invalid == "retry":
                again = self.epsilon_closure(self.move(self._current, symbol))
                if again:
                    self._current, recovered = again, True
                    return StepResult("{" + ",".join(sorted(again)) + "}", True, True, note + " (recovered)")
        return StepResult("{" + ",".join(sorted(self._current)) + "}", False, recovered, note)

    def tick(self, now: Optional[float] = None) -> bool:
        if self.timeout_s is None or self._last_input is None:
            return False
        now = self._clock() if now is None else now
        if now - self._last_input > self.timeout_s:
            self.reset()
            return True
        return False

    # ----------------------------------------------------------- reporting
    def transition_table(self) -> List[Tuple[str, str, str]]:
        order = {s: i for i, s in enumerate(self.states)}
        rows = [(s, a, ",".join(sorted(t))) for (s, a), t in self.transitions.items()]
        return sorted(rows, key=lambda r: (order[r[0]], r[1]))

    def format_table(self) -> str:
        out = [f"{self.name}: start={self.start} accepting={sorted(self.accepting)}",
               f"{'state':<14} | {'symbol':<4} | next-set"]
        out += [f"{s:<14} | {a:<4} | {{{t}}}" for s, a, t in self.transition_table()]
        return "\n".join(out)

    def edge_list(self) -> List[Tuple[str, str, str]]:
        edges = [(s, a, d) for (s, a), ts in self.transitions.items() for d in ts]
        return [(s, d, compress_symbols(v, self.alphabet, self.universe_label)) for (s, d), v in merge_edges(edges).items()]

    def to_dot(self, highlight: Optional[Iterable[str]] = None) -> str:
        hl = self._current if highlight is None else highlight
        return build_dot(self.name, self.states, self.start, self.accepting, self.edge_list(), hl)
