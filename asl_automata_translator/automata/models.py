"""Concrete automata used by the application. Everything is built from plain
transition dictionaries so the rules are readable and match the diagrams.

  1. Gesture lifecycle DFA       - segmentation phases (IDLE/TRACKING/COMMITTED)
  2. Fingerspelling DFA + FST    - validate and translate letter sequences
  3. Dictionary (trie) DFA       - is the spelled prefix a known word?
  4. Sentence DFA / Gloss FST    - vocabulary-sign sequences -> English words
  5. Trajectory NFA -> DFA       - J and Z strokes
  6. Phrase NFA -> DFA + FST     - predefined multi-sign phrases
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

from .dfa import DFA
from .fst import FST
from .nfa import EPSILON, NFA
from .subset import SubsetResult, nfa_to_dfa

LETTERS: List[str] = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
SPACE = "<SPACE>"
END = "<END>"

# --------------------------------------------------------------------------
# 1. Gesture lifecycle DFA (used by the gesture segmenters)
# --------------------------------------------------------------------------
EVENTS = ["NO_HAND", "CAND", "READY", "HOLD", "REARM"]
IDLE, TRACKING, COMMITTED = "IDLE", "TRACKING", "COMMITTED"


def build_gesture_lifecycle_dfa(name: str = "Gesture lifecycle DFA") -> DFA:
    """Input symbols are per-frame EVENTS computed by the segmenter:
    NO_HAND hand absent | CAND candidate forming | READY candidate satisfied duration,
    vote and confidence tests | HOLD same gesture still held / waiting | REARM different
    gesture or movement after a commit.  A symbol is *emitted* only on the edge
    X -> COMMITTED (X != COMMITTED), so a held gesture cannot repeat."""
    t: Dict[Tuple[str, str], str] = {}
    for s in (IDLE, TRACKING, COMMITTED):
        t[(s, "NO_HAND")] = IDLE
        t[(s, "READY")] = COMMITTED
        t[(s, "REARM")] = TRACKING
    t[(IDLE, "CAND")] = TRACKING
    t[(TRACKING, "CAND")] = TRACKING
    t[(COMMITTED, "CAND")] = TRACKING
    t[(IDLE, "HOLD")] = IDLE
    t[(TRACKING, "HOLD")] = TRACKING
    t[(COMMITTED, "HOLD")] = COMMITTED
    return DFA([IDLE, TRACKING, COMMITTED], EVENTS, t, IDLE, [COMMITTED], name=name,
               on_invalid="ignore", universe_label="any event")


# --------------------------------------------------------------------------
# 2. Fingerspelling DFA (validation) and FST (translation)
#    F0 = between words / start, F1 = inside a word, F2 = word finished
# --------------------------------------------------------------------------
def _fingerspelling_edges() -> List[Tuple[str, str, str]]:
    e = [("F0", a, "F1") for a in LETTERS]
    e += [("F1", a, "F1") for a in LETTERS]
    e += [("F2", a, "F1") for a in LETTERS]
    e += [("F1", SPACE, "F0"), ("F1", END, "F2"), ("F2", SPACE, "F0")]
    return e


def build_fingerspelling_dfa() -> DFA:
    t = {(s, a): d for s, a, d in _fingerspelling_edges()}
    return DFA(["F0", "F1", "F2"], LETTERS + [SPACE, END], t, "F0", ["F0", "F2"],
               name="Fingerspelling DFA", on_invalid="ignore", universe_label="any symbol")


def build_fingerspelling_fst() -> FST:
    t: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for a in LETTERS:
        t[("F0", a)] = ("F1", a)
        t[("F1", a)] = ("F1", a)
        t[("F2", a)] = ("F1", " " + a)      # a new word after a finished one gets a space
    t[("F1", SPACE)] = ("F0", " ")
    t[("F1", END)] = ("F2", "")
    t[("F2", SPACE)] = ("F0", " ")
    return FST(["F0", "F1", "F2"], LETTERS + [SPACE, END], t, "F0", ["F0", "F2"],
               name="Fingerspelling FST", on_invalid="ignore")


# --------------------------------------------------------------------------
# 3. Dictionary DFA (trie): states are prefixes
# --------------------------------------------------------------------------
def build_dictionary_dfa(words: Iterable[str]) -> DFA:
    root = "ROOT"
    states, trans, accepting = [root], {}, []
    for w in sorted({w.upper() for w in words if w and w.isalpha()}):
        cur = root
        for i, ch in enumerate(w):
            nxt = w[: i + 1]
            if nxt not in states:
                states.append(nxt)
            trans[(cur, ch)] = nxt
            cur = nxt
        accepting.append(cur)
    return DFA(states, LETTERS, trans, root, accepting, name="Dictionary DFA (trie)", on_invalid="trap")


# --------------------------------------------------------------------------
# 4. Sentence DFA (vocabulary mode) and Gloss FST
# --------------------------------------------------------------------------
def build_sentence_dfa(tokens: Sequence[str]) -> DFA:
    """S0 empty, S1 has at least one sign, S2 sentence finished."""
    t: Dict[Tuple[str, str], str] = {}
    for tok in tokens:
        t[("S0", tok)] = "S1"
        t[("S1", tok)] = "S1"
        t[("S2", tok)] = "S1"
    t[("S1", END)] = "S2"
    return DFA(["S0", "S1", "S2"], list(tokens) + [END], t, "S0", ["S2"], name="Sentence DFA (vocabulary)",
               on_invalid="ignore", universe_label="any sign")


def _cap(word: str) -> str:
    return word[:1].upper() + word[1:]


def build_gloss_fst(vocab: Sequence[dict]) -> FST:
    """Word-by-word gloss -> English. NOT a grammatical ASL-to-English translation."""
    t: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for v in vocab:
        w = v["english"]
        t[("G0", v["id"])] = ("G1", _cap(w))
        t[("G1", v["id"])] = ("G1", " " + w)
        t[("G2", v["id"])] = ("G1", " " + _cap(w))
    t[("G1", END)] = ("G2", "")
    return FST(["G0", "G1", "G2"], [v["id"] for v in vocab] + [END], t, "G0", ["G2"],
               name="Gloss FST (vocabulary to English)", on_invalid="ignore", max_label_lines=8)


# --------------------------------------------------------------------------
# 5. Trajectory NFAs for the dynamic letters J and Z.
#    Input symbols are 8 stroke directions (image y axis up):
#       R UR U UL L DL D DR
#    A pattern variant is a list of symbol groups; each group means "one or more
#    strokes drawn from this set". Several variants are joined by epsilon moves
#    from the start state, which makes the NFA genuinely nondeterministic.
# --------------------------------------------------------------------------
DIRECTIONS = ["R", "UR", "U", "UL", "L", "DL", "D", "DR"]

LETTER_PATTERNS: Dict[str, Dict[str, List[List[str]]]] = {
    "J": {  # hook: go down, then curve back left/up
        "a": [["D"], ["DL", "L", "UL"]],
        "b": [["D", "DL"], ["L", "UL", "U"]],
    },
    "Z": {  # top bar right, diagonal down-left, bottom bar right
        "a": [["R", "UR", "DR"], ["DL", "D", "L"], ["R", "UR", "DR"]],
        "b": [["R", "UR", "DR"], ["D", "DL"], ["L", "DL"], ["R", "UR", "DR"]],
    },
}


def build_trajectory_nfa(letter: str) -> NFA:
    variants = LETTER_PATTERNS[letter]
    states, trans, accepting = ["q0"], {}, []

    def add(src: str, sym: str, dst: str) -> None:
        trans.setdefault((src, sym), set()).add(dst)

    for vname, groups in variants.items():
        names = [f"{vname}{i}" for i in range(len(groups) + 1)]
        states += names
        add("q0", EPSILON, names[0])
        for i, group in enumerate(groups):
            for sym in group:
                add(names[i], sym, names[i + 1])
                add(names[i + 1], sym, names[i + 1])
        accepting.append(names[-1])
    return NFA(states, DIRECTIONS, trans, "q0", accepting, name=f"{letter} stroke NFA",
               universe_label="any stroke")


def build_trajectory_recognizers(letters: Iterable[str] = ("J", "Z")) -> Dict[str, SubsetResult]:
    return {L: nfa_to_dfa(build_trajectory_nfa(L), name=f"{L} stroke DFA (from subset construction)",
                          short_names=True, on_invalid="ignore", universe_label="any stroke")
            for L in letters}


# --------------------------------------------------------------------------
# 6. Phrase automata
# --------------------------------------------------------------------------
def build_phrase_nfa(phrases: Sequence[dict]) -> NFA:
    """One chain of states per phrase, all entered from q0 by epsilon moves."""
    states, trans, accepting, alphabet = ["q0"], {}, [], []
    for ph in phrases:
        chain = [f"{ph['id']}:{i}" for i in range(len(ph["gloss"]) + 1)]
        states += chain
        trans.setdefault(("q0", EPSILON), set()).add(chain[0])
        for i, tok in enumerate(ph["gloss"]):
            trans.setdefault((chain[i], tok), set()).add(chain[i + 1])
            alphabet.append(tok)
        accepting.append(chain[-1])
    return NFA(states, alphabet, trans, "q0", accepting, name="Phrase NFA", universe_label="any sign")


def build_phrase_dfa(phrases: Sequence[dict]) -> Tuple[SubsetResult, NFA]:
    nfa = build_phrase_nfa(phrases)
    return nfa_to_dfa(nfa, name="Phrase DFA (from subset construction)", short_names=True,
                      on_invalid="ignore", universe_label="any sign"), nfa


def build_phrase_fst(phrases: Sequence[dict]) -> FST:
    """Trie over gloss tokens (no output); the English sentence is emitted on <END>."""
    states, trans, alphabet = ["ROOT", "DONE"], {}, []
    node: Dict[Tuple[str, ...], str] = {(): "ROOT"}
    for ph in phrases:
        prefix: Tuple[str, ...] = ()
        for tok in ph["gloss"]:
            nxt = prefix + (tok,)
            if nxt not in node:
                node[nxt] = " ".join(nxt)
                states.append(node[nxt])
            trans[(node[prefix], tok)] = (node[nxt], "")
            alphabet.append(tok)
            prefix = nxt
        trans[(node[prefix], END)] = ("DONE", ph["english"])
    return FST(states, list(dict.fromkeys(alphabet)) + [END], trans, "ROOT", ["DONE"],
               name="Phrase FST (gloss to English)", on_invalid="ignore", max_label_lines=6)
