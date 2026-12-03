from automata.dot import count_edges
from automata.models import *   # noqa: F401,F403
from automata.models import (build_dictionary_dfa, build_gesture_lifecycle_dfa, build_sentence_dfa,
                             build_trajectory_recognizers)
from core.config import load_vocabulary


def test_lifecycle_emission_edge_only():
    d = build_gesture_lifecycle_dfa()
    emitted = 0
    prev = d.state
    for ev in ["NO_HAND", "CAND", "CAND", "READY", "HOLD", "READY", "HOLD", "REARM", "CAND", "READY", "NO_HAND"]:
        d.step(ev)
        if d.state == "COMMITTED" and prev != "COMMITTED":
            emitted += 1
        prev = d.state
    assert emitted == 2          # the duplicate READY while held did NOT emit


def test_lifecycle_total_function():
    d = build_gesture_lifecycle_dfa()
    assert len(d.transitions) == len(d.states) * len(d.alphabet)


def test_dictionary_trie_prefix_word_unknown():
    d = build_dictionary_dfa(["hello", "help", "hi"])
    for c in "HEL":
        d.step(c)
    assert not d.is_accepting and d.state == "HEL"
    d.step("P"); assert d.is_accepting
    d.reset()
    for c in "HX":
        d.step(c)
    assert d.is_trapped


def test_sentence_dfa_rejects_empty_end():
    d = build_sentence_dfa([v["id"] for v in load_vocabulary()])
    assert not d.accepts(["<END>"]) and d.accepts(["HELP", "<END>"])


def test_trajectory_dfas_accept_expected_and_reject_wrong():
    r = build_trajectory_recognizers(["J", "Z"])
    z, j = r["Z"].dfa, r["J"].dfa
    assert z.accepts(["R", "DL", "R"]) and z.accepts(["R", "D", "L", "R"]) and z.accepts(["UR", "DL", "DR"])
    assert not z.accepts(["R", "DL"]) and not z.accepts(["D", "L"])
    assert j.accepts(["D", "DL"]) and j.accepts(["D", "L"]) and not j.accepts(["R", "DL", "R"])
    assert not j.accepts(["D"])


def test_dot_edge_counts_match_transition_groups():
    d = build_gesture_lifecycle_dfa()
    groups = {(s, t) for (s, _a), t in d.transitions.items()}
    assert count_edges(d.to_dot()) == len(groups)
