import json

import pytest

from core.config import CONFIG_DIR, load_alphabet, load_phrases, load_settings, load_vocabulary
from recognition.labels import ALPHABET, DYNAMIC_LETTERS, STATIC_LETTERS, VOCABULARY


def test_alphabet_complete_and_J_Z_dynamic():
    assert ALPHABET == list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert DYNAMIC_LETTERS == ["J", "Z"] and len(STATIC_LETTERS) == 24
    assert set(load_settings()["dynamic_letters"]) == {"J", "Z"}


def test_vocabulary_size_and_required_fields():
    v = load_vocabulary()
    assert 20 <= len(v) <= 30 and len({s["id"] for s in v}) == len(v)
    for s in v:
        assert {"id", "english", "hands", "handshape", "movement", "orientation", "location", "verified"} <= set(s)
        assert s["hands"] in (1, 2)
    assert not any(s["verified"] for s in v), "signs must stay unverified until a human checks them"


def test_phrases_use_only_vocabulary_tokens_and_count():
    ph, ids = load_phrases(), set(VOCABULARY)
    assert 5 <= len(ph) <= 10
    assert all(t in ids for p in ph for t in p["gloss"])
    assert len({p["id"] for p in ph}) == len(ph)


def test_camera_failure_is_a_clean_error():
    cv2 = pytest.importorskip("cv2")
    from camera.capture import CameraError, CameraStream
    cam = CameraStream(index=99)
    with pytest.raises(CameraError):
        cam.open()
    assert cam.read()[0] is False


def test_real_camera_smoke_if_available():
    cv2 = pytest.importorskip("cv2")
    from camera.capture import CameraStream
    if not CameraStream.list_cameras(1):
        pytest.skip("no webcam attached (functional camera test must be run on a machine with a camera)")
    cam = CameraStream(0); cam.open()
    ok, frame, _t = cam.read(); cam.close()
    assert ok and frame.ndim == 3


def test_hand_detector_requires_mediapipe_or_reports_it():
    from detection.hand_detector import DetectorUnavailable, HandDetector
    try:
        import mediapipe  # noqa: F401
    except ImportError:
        with pytest.raises(DetectorUnavailable):
            HandDetector(None)
    else:
        pytest.skip("MediaPipe present: run python main.py --check and the collection tool for a live test")


def test_all_diagrams_generate_from_real_objects(tmp_path, monkeypatch):
    import diagrams.generate as g
    monkeypatch.setattr(g, "DIAGRAM_DIR", tmp_path)
    g.main()
    names = {p.stem for p in tmp_path.glob("*.dot")}
    assert len(names) == 12 and "06_nfa_to_dfa_Z" in names and "10_fst_phrase_translation" in names
    assert "digraph" in (tmp_path / "12_phrase_dfa.dot").read_text()
