"""Shared Graphviz DOT helpers. Every diagram is generated from the real automaton
objects, so the pictures always match the implemented transition rules."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
HIGHLIGHT_FILL = "#ffd54f"


def esc(text: object) -> str:
    return str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def compress_symbols(symbols: Iterable[str], universe: Optional[Iterable[str]] = None,
                     universe_label: str = "any symbol") -> str:
    """Readable edge label: A-Z collapse, or 'any ...' when the edge covers the whole alphabet."""
    syms = set(symbols)
    if universe is not None and len(syms) > 6 and syms == set(universe):
        return universe_label
    if set(LETTERS) <= syms:
        return ", ".join(["A–Z"] + sorted(syms - set(LETTERS)))
    return ", ".join(sorted(syms))


def merge_edges(edges: Iterable[Tuple[str, str, str]]) -> Dict[Tuple[str, str], List[str]]:
    """(src, symbol, dst) triples -> {(src, dst): [symbols]}"""
    grouped: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for src, sym, dst in edges:
        grouped[(src, dst)].append(sym)
    return grouped


def build_dot(name: str, states: Sequence[str], start: str, accepting: Iterable[str],
              labelled_edges: Iterable[Tuple[str, str, str]], highlight: Iterable[str] = (),
              hidden: Iterable[str] = (), rankdir: str = "LR") -> str:
    acc, hl, hid = set(accepting), set(highlight), set(hidden)
    lines = [f'digraph "{esc(name)}" {{', f"  rankdir={rankdir};",
             '  labelloc="t"; fontname="Helvetica"; fontsize=14;',
             f'  label="{esc(name)}";',
             '  node [shape=circle, fontname="Helvetica", fontsize=11];',
             '  edge [fontname="Helvetica", fontsize=10];',
             '  __start [shape=point, label=""];']
    for s in states:
        if s in hid and s not in hl:
            continue
        attrs = []
        if s in acc:
            attrs.append("shape=doublecircle")
        if s in hl:
            attrs.append(f'style=filled, fillcolor="{HIGHLIGHT_FILL}"')
        lines.append(f'  "{esc(s)}" [{", ".join(attrs)}];' if attrs else f'  "{esc(s)}";')
    lines.append(f'  __start -> "{esc(start)}";')
    for src, dst, label in labelled_edges:
        if (src in hid and src not in hl) or (dst in hid and dst not in hl):
            continue
        lines.append(f'  "{esc(src)}" -> "{esc(dst)}" [label="{esc(label)}"];')
    lines.append("}")
    return "\n".join(lines)


def count_edges(dot: str) -> int:
    """Number of transition arrows in a DOT string (start arrow excluded)."""
    return sum(1 for ln in dot.splitlines() if "->" in ln and not ln.strip().startswith("__start"))
