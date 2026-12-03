from automata.nfa import EPSILON, NFA

# strings over {a,b} that end in "ab" OR "bb"  (two alternative endings, via epsilon)
def make():
    t = {("q0", EPSILON): {"p0", "r0"},
         ("p0", "a"): {"p0"}, ("p0", "b"): {"p0", "p1"}, ("p1", "b"): {"p2"},      # ...bb
         ("r0", "a"): {"r0", "r1"}, ("r0", "b"): {"r0"}, ("r1", "b"): {"r2"}}      # ...ab
    return NFA(["q0", "p0", "p1", "p2", "r0", "r1", "r2"], ["a", "b"], t, "q0", ["p2", "r2"])


def test_epsilon_closure_and_acceptance():
    n = make()
    assert n.epsilon_closure({"q0"}) == {"q0", "p0", "r0"}
    for s in ("ab", "bb", "aab", "abb"):
        assert n.accepts(list(s)), s
    for s in ("a", "ba", "aa", ""):
        assert not n.accepts(list(s)), s


def test_multiple_active_states():
    n = make()
    tr = n.trace(list("ab"))
    assert len(tr[-1]) > 1                     # genuinely nondeterministic: several active states
    n.step("a"); n.step("b")
    assert n.is_accepting and {"r2", "p1"} <= n.current_states


def test_invalid_input_recovery_and_reset():
    n = make()
    r = n.step("z")
    assert not r.valid
    n.step("a"); n.reset()
    assert n.current_states == n.epsilon_closure({"q0"})
