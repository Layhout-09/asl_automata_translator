import random
from automata.fst import FST
from automata.models import (END, LETTERS, SPACE, build_fingerspelling_dfa, build_fingerspelling_fst,
                             build_gloss_fst, build_phrase_fst)
from core.config import load_phrases, load_vocabulary

def test_toy_fst_outputs_and_acceptance():
    t = {("s", "a"): ("s", "1"), ("s", "b"): ("f", "")}
    f = FST(["s", "f"], ["a", "b"], t, "s", ["f"])
    assert f.transduce(list("aab")) == ("11", True)
    assert f.transduce(list("aa")) == ("11", False)
    assert f.transduce(list("bb"))[1] is False          # invalid second b
    r = f.step("x"); assert not r.valid
    f.reset(); assert f.step("a").output == "1"


def test_fingerspelling_hello_world():
    f = build_fingerspelling_fst()
    seq = list("HELLO") + [END, SPACE] + list("WORLD") + [END]
    assert f.transduce(seq) == ("HELLO WORLD", True)
    assert f.transduce(list("HELLO") + [END] + list("HI") + [END])[0] == "HELLO HI"   # auto space after END
    assert f.transduce(list("HELLO"))[1] is False       # unfinished word is not accepted
    assert f.transduce([END])[1] is False


def test_fst_domain_equals_dfa_language():
    dfa, fst = build_fingerspelling_dfa(), build_fingerspelling_fst()
    random.seed(3)
    alphabet = LETTERS[:4] + [SPACE, END]
    for _ in range(3000):
        s = [random.choice(alphabet) for _ in range(random.randint(0, 8))]
        assert dfa.accepts(s) == fst.accepts_input(s), s


def test_gloss_fst_capitalisation_and_spacing():
    f = build_gloss_fst(load_vocabulary())
    assert f.transduce(["I-ME", "WANT", "WATER", END]) == ("I want water", True)
    assert f.transduce(["HELLO", "FRIEND", END])[0] == "Hello friend"


def test_phrase_fst_every_phrase_and_prefix_behaviour():
    ph = load_phrases(); f = build_phrase_fst(ph)
    for p in ph:
        assert f.transduce(p["gloss"] + [END]) == (p["english"], True)
    assert f.transduce(["I-ME", "NEED", END])[1] is False        # incomplete phrase rejected
    assert f.transduce([END])[1] is False


def test_fst_dot_and_table_are_generated():
    f = build_phrase_fst(load_phrases())
    assert "digraph" in f.to_dot() and "ROOT" in f.format_table()
