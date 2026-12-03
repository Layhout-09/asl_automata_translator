"""Integration tests: synthetic landmark frames + STUB classifiers.
They verify wiring (segmentation -> automata -> FST -> text), not recognition accuracy."""
from core.config import load_phrases, load_settings, load_vocabulary
from translation.pipeline import TranslationPipeline
from tests.helpers import StubDynamic, StubStatic, Z_PATH, J_PATH, absent, path_frames, still


def make(static=None, dynamic=None, mode="alphabet"):
    p = TranslationPipeline(load_settings(), load_vocabulary(), load_phrases(), static, dynamic)
    p.set_mode(mode)
    return p


def run(p, frames):
    commits = []
    for f in frames:
        u = p.process(f)
        if u.commit:
            commits.append(u.commit)
    return commits


def pose(stub, label, t0, dur):
    stub.label = label
    return still(t0, dur)


def test_fingerspelling_hello_via_held_poses_and_release():
    stub = StubStatic()
    p = make(stub)
    t, commits = 0.0, []
    for ch in "HELLO":
        commits += run(p, pose(stub, ch, t, 0.9)); t += 0.9
        commits += run(p, absent(t, 0.4)); t += 0.4          # release between letters (needed for LL)
    assert commits == list("HELLO")
    p.finish_word()
    assert p.finger.text == "HELLO" and p.finger.dfa.state == "F2"
    assert p.finger.word_status == "" and p.finger.dfa.is_accepting


def test_dictionary_status_and_unknown_word():
    p = make(StubStatic())
    for c in "HEL":
        p.feed_letter(c)
    assert p.finger.word_status == "prefix of a known word"
    p.feed_letter("L"); p.feed_letter("O"); assert p.finger.word_status == "known word"      # HELLO
    p.feed_letter("Z"); assert p.finger.word_status == "not in dictionary"


def test_held_letter_emits_once_and_missing_hands_emit_nothing():
    stub = StubStatic("A")
    p = make(stub)
    assert run(p, still(0, 4.0)) == ["A"]
    p2 = make(StubStatic("A"))
    assert run(p2, absent(0, 3.0)) == []


def test_invalid_symbol_sequence_is_rejected_by_dfa():
    p = make(StubStatic())
    p.finish_word()                       # <END> with no letters is invalid
    assert p.finger.text == "" and any("Ignored" in m for m in p.messages)
    p.add_space(); assert p.finger.text == ""


def test_space_backspace_and_finish_sentence_history():
    p = make(StubStatic())
    for c in "HI": p.feed_letter(c)
    p.add_space()
    for c in "YOUX": p.feed_letter(c)
    p.backspace()
    assert p.finger.text == "HI YOU"
    p.finish_sentence()
    assert p.history[-1]["english"] == "HI YOU" and p.finger.text == ""


def test_dynamic_letter_Z_recognised_and_pose_not_repeated():
    stub = StubStatic("D")
    p = make(stub)
    frames = still(0, 0.15) + path_frames(0.15, Z_PATH) + still(1.8, 2.0, x=0.3 + 4 * 0.1 / 1.3333, y=0.3 + 0.4)
    assert run(p, frames) == ["Z"]


def test_dynamic_letter_J_needs_I_handshape_when_model_present():
    def frames():
        mv = path_frames(0.15, J_PATH)
        return still(0, 0.15, x=0.3 + 2 * 0.1 / 1.3333, y=0.3) + mv + still(mv[-1].t + 0.05, 1.5, x=0.3, y=0.9)
    p = make(StubStatic("I"))
    assert run(p, frames()) == ["J"]                      # and the held I pose is NOT emitted afterwards
    wrong = make(StubStatic("B"))
    assert "J" not in run(wrong, frames())


def test_vocabulary_mode_one_commit_per_sign_and_gloss_fst_text():
    stub = StubDynamic("WANT")
    p = make(dynamic=stub, mode="vocabulary")
    t, commits = 0.0, []
    for lab in ("I-ME", "WANT", "WATER"):
        stub.label = lab
        commits += run(p, path_frames(t, [(0, 0), (5, 0), (0, 0)]) + absent(t + 1.5, 0.8)); t += 3.0
    assert commits == ["I-ME", "WANT", "WATER"]
    assert p.vocab_tr.text == "I want water" and p.vocab_tr.gloss == ["I-ME", "WANT", "WATER"]
    p.finish_sentence()
    assert p.history[-1]["english"] == "I want water."


def test_low_confidence_sign_ignored():
    p = make(dynamic=StubDynamic("HELP", conf=0.2), mode="vocabulary")
    assert run(p, path_frames(0, [(0, 0), (5, 0), (0, 0)]) + absent(1.5, 1.0)) == []
    assert any("Low confidence" in m for m in p.messages)


def test_phrase_mode_end_to_end():
    stub = StubDynamic()
    p = make(dynamic=stub, mode="phrase")
    t = 0.0
    for lab in ("I-ME", "NEED", "HELP"):
        stub.label = lab
        run(p, path_frames(t, [(0, 0), (5, 0), (0, 0)]) + absent(t + 1.5, 0.8)); t += 3.0
    assert p.phrase_output == ["I need help."] and p.history[-1]["gloss"] == "I-ME NEED HELP"


def test_missing_models_degrade_gracefully():
    p = make(None, None, "alphabet")
    run(p, still(0, 1.0))
    assert any("Static model not trained" in m for m in p.messages)
    q = make(None, None, "vocabulary")
    run(q, path_frames(0, [(0, 0), (5, 0)]) + absent(1.0, 1.0))
    assert any("Dynamic model not trained" in m for m in q.messages)


def test_reset_clears_everything_and_snapshot_is_complete():
    p = make(StubStatic())
    for c in "HI": p.feed_letter(c)
    p.reset_all()
    snap = p.snapshot()
    assert snap["finger_text"] == "" and snap["automata"]["Fingerspelling DFA"] == "F0"
    for name in p.automaton_names():
        obj, hl = p.automaton(name)
        assert "digraph" in obj.to_dot(hl)


def test_idle_class_is_never_committed():
    assert run(make(StubStatic("_IDLE")), still(0, 3.0)) == []
    assert run(make(dynamic=StubDynamic("_IDLE"), mode="vocabulary"),
               path_frames(0, [(0, 0), (5, 0), (0, 0)]) + absent(1.5, 1.0)) == []
