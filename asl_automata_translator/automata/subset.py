"""Subset construction: NFA -> equivalent DFA.

Algorithm (Rabin-Scott)
  1. q0' = eps-closure({q0})
  2. for every unprocessed DFA state S and every symbol a:
         T = eps-closure( move(S, a) )
         if T is not empty: add edge S --a--> T (and T to the worklist if new)
  3. a DFA state is accepting if it contains at least one NFA accepting state.
The empty set is the implicit dead state: its transitions are simply omitted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple

from .dfa import DFA
from .nfa import NFA


@dataclass
class SubsetStep:
    source: str
    symbol: str
    moved: FrozenSet[str]
    closure: FrozenSet[str]
    target: str
    is_new: bool


@dataclass
class SubsetResult:
    dfa: DFA
    steps: List[SubsetStep] = field(default_factory=list)
    state_map: Dict[str, FrozenSet[str]] = field(default_factory=dict)  # DFA state -> NFA subset

    def format_steps(self) -> str:
        def fs(x: FrozenSet[str]) -> str:
            return "{" + ",".join(sorted(x)) + "}" if x else "{}"
        rows = ["source | symbol | move(S,a) | eps-closure | target"]
        for st in self.steps:
            rows.append(f"{st.source} | {st.symbol} | {fs(st.moved)} | {fs(st.closure)} | "
                        f"{st.target}{' (new)' if st.is_new else ''}")
        return "\n".join(rows)

    def format_mapping(self) -> str:
        return "\n".join(f"{k} = {{{', '.join(sorted(v))}}}" for k, v in self.state_map.items())


def _name(subset: FrozenSet[str]) -> str:
    return "{" + ",".join(sorted(subset)) + "}"


def nfa_to_dfa(nfa: NFA, name: Optional[str] = None, short_names: bool = False, **dfa_kwargs) -> SubsetResult:
    start_set = nfa.epsilon_closure({nfa.start})
    names: Dict[FrozenSet[str], str] = {}

    def label(s: FrozenSet[str]) -> str:
        if s not in names:
            names[s] = f"D{len(names)}" if short_names else _name(s)
        return names[s]

    label(start_set)
    work, seen = [start_set], {start_set}
    transitions: Dict[Tuple[str, str], str] = {}
    steps: List[SubsetStep] = []
    for S in work:  # list grows while iterating (BFS)
        for a in sorted(nfa.alphabet):
            moved = nfa.move(S, a)
            T = nfa.epsilon_closure(moved)
            if not T:
                continue
            new = T not in seen
            if new:
                seen.add(T)
                work.append(T)
            transitions[(label(S), a)] = label(T)
            steps.append(SubsetStep(label(S), a, moved, T, label(T), new))
    states = [names[s] for s in work]
    accepting = [names[s] for s in work if s & nfa.accepting]
    kwargs = dict(universe_label=nfa.universe_label)
    kwargs.update(dfa_kwargs)
    dfa = DFA(states, nfa.alphabet, transitions, names[start_set], accepting,
              name=name or f"{nfa.name} (subset DFA)", **kwargs)
    return SubsetResult(dfa, steps, {names[s]: s for s in work})
