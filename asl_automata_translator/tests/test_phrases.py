from core.config import load_phrases
from translation.phrases import PhraseMatcher


def feed_all(m, toks, t0=0.0, dt=0.5):
    evs = []
    for i, tok in enumerate(toks):
        evs += m.feed(tok, t0 + i * dt)
    return evs


def kinds(evs):
    return [e.kind for e in evs]


def test_every_configured_phrase_completes_with_correct_english():
    for p in load_phrases():
        m = PhraseMatcher(load_phrases(), timeout_s=3.0)
        evs = feed_all(m, p["gloss"])
        evs += m.tick(100.0)                   # lets accepting-but-extendable phrases finish by timeout
        done = [e for e in evs if e.kind == "complete"]
        assert len(done) == 1 and done[0].english == p["english"] and done[0].phrase_id == p["id"]


def test_prefix_phrase_waits_then_longer_phrase_wins():
    m = PhraseMatcher(load_phrases(), 3.0)
    evs = feed_all(m, ["THANK-YOU", "FRIEND"])
    assert [e.english for e in evs if e.kind == "complete"] == ["Thank you, friend."]


def test_prefix_phrase_completes_on_timeout():
    m = PhraseMatcher(load_phrases(), 3.0)
    assert "complete" not in kinds(m.feed("THANK-YOU", 0.0))
    assert m.tick(1.0) == []
    assert [e.english for e in m.tick(3.5)] == ["Thank you."]


def test_incomplete_phrase_is_discarded_on_timeout():
    m = PhraseMatcher(load_phrases(), 3.0)
    feed_all(m, ["I-ME", "NEED"])
    ev = m.tick(10.0)
    assert kinds(ev) == ["discard"] and m.buffer == []


def test_recovery_after_wrong_sign():
    m = PhraseMatcher(load_phrases(), 3.0)
    evs = feed_all(m, ["I-ME", "NEED", "I-ME", "UNDERSTAND"])
    assert "discard" in kinds(evs)
    assert [e.english for e in evs if e.kind == "complete"] == ["I understand."]


def test_unknown_start_token_ignored():
    m = PhraseMatcher(load_phrases(), 3.0)
    assert kinds(m.feed("HELP", 0.0)) == ["ignored"] and m.buffer == []


def test_manual_finish():
    m = PhraseMatcher(load_phrases(), 3.0)
    feed_all(m, ["THANK-YOU"])
    assert [e.kind for e in m.finish()] == ["complete"]
    assert m.finish() == []
