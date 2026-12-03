import pytest
from automata.dfa import DFA, TRAP_STATE
from automata.dot import count_edges

# language: binary strings with an even number of 1s
EVEN = dict(states=["E", "O"], alphabet=["0", "1"],
            transitions={("E", "0"): "E", ("E", "1"): "O", ("O", "0"): "O", ("O", "1"): "E"},
            start="E", accepting=["E"])


def test_accepts_and_rejects():
    d = DFA(**EVEN)
    assert d.accepts("0110") and d.accepts("") and not d.accepts("10")
    assert d.run("11") == ["E", "O", "E"]


def test_invalid_symbol_policies():
    d = DFA(**EVEN, on_invalid="ignore")
    d.step("1")
    r = d.step("x")
    assert not r.valid and d.state == "O"
    d = DFA(**EVEN, on_invalid="reset"); d.step("1"); d.step("x"); assert d.state == "E"
    d = DFA(**EVEN, on_invalid="trap"); d.step("x"); assert d.state == TRAP_STATE and d.is_trapped
    assert not d.step("1").valid and d.state == TRAP_STATE
    d.reset(); assert d.state == "E"


def test_retry_policy_recovers_from_start():
    t = {("A", "x"): "B", ("B", "y"): "C"}
    d = DFA(["A", "B", "C"], ["x", "y"], t, "A", ["C"], on_invalid="retry")
    d.step("x"); d.step("x")                      # x from B is invalid -> restart at A, retry x -> B
    r = d.step("y")
    assert d.state == "C" and r.valid


def test_timeout_resets_with_injected_clock():
    now = [0.0]
    d = DFA(**EVEN, timeout_s=2.0, clock=lambda: now[0])
    d.step("1"); assert d.state == "O"
    now[0] = 1.0; assert not d.tick() and d.state == "O"
    now[0] = 3.5; assert d.tick() and d.state == "E"


def test_validation_errors():
    with pytest.raises(ValueError):
        DFA(["A"], ["a"], {("A", "a"): "Z"}, "A", [])
    with pytest.raises(ValueError):
        DFA(["A"], ["a"], {}, "B", [])
    with pytest.raises(ValueError):
        DFA(["A"], ["a"], {}, "A", [], on_invalid="bogus")


def test_dot_matches_transitions():
    d = DFA(**EVEN)
    assert count_edges(d.to_dot()) == 4        # nothing merged: all four edges have distinct (src,dst)
    assert "fillcolor" in d.to_dot(["E"])
