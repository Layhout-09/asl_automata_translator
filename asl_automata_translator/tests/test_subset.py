import itertools
from automata.models import build_phrase_nfa, build_trajectory_nfa, DIRECTIONS
from automata.subset import nfa_to_dfa
from core.config import load_phrases
from tests.test_nfa import make


def test_equivalence_on_all_short_strings():
    n = make(); d = nfa_to_dfa(n).dfa
    for L in range(0, 7):
        for s in itertools.product("ab", repeat=L):
            assert n.accepts(list(s)) == d.accepts(list(s)), s


def test_dfa_has_no_epsilon_and_is_deterministic():
    res = nfa_to_dfa(make())
    assert len({(s, a) for (s, a) in res.dfa.transitions}) == len(res.dfa.transitions)
    assert all(isinstance(t, str) for t in res.dfa.transitions.values())
    assert any(len(v) > 1 for v in res.state_map.values())       # states are subsets of NFA states


def test_trajectory_nfa_dfa_equivalence_random_strings():
    import random
    random.seed(0)
    for letter in ("J", "Z"):
        nfa = build_trajectory_nfa(letter)
        dfa = nfa_to_dfa(nfa, short_names=True).dfa
        for _ in range(1500):
            s = [random.choice(DIRECTIONS) for _ in range(random.randint(0, 6))]
            assert nfa.accepts(s) == dfa.accepts(s), (letter, s)


def test_phrase_nfa_dfa_equivalence_on_phrases():
    ph = load_phrases(); nfa = build_phrase_nfa(ph); dfa = nfa_to_dfa(nfa, short_names=True).dfa
    for p in ph:
        assert nfa.accepts(p["gloss"]) and dfa.accepts(p["gloss"])
        assert not dfa.accepts(p["gloss"][:-1]) or any(q["gloss"] == p["gloss"][:-1] for q in ph)
    assert not dfa.accepts(["HELP", "HELP"])
