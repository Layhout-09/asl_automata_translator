"""Code-path tests for collection storage, preprocessing and training.
DATA IS SYNTHETIC and only proves the scripts run; it says nothing about ASL accuracy."""
import json
import sys

import numpy as np
import pytest

from dataset import io as dio
from dataset.train import split_indices
from tests.helpers import frame, hand, path_frames, still


def test_recording_roundtrip_contains_required_fields(tmp_path):
    frames = still(0, 0.5)
    p = dio.save_recording("P01", "A", "static", frames, "Right", root=tmp_path)
    raw = json.loads(p.read_text())
    for k in ("participant_id", "label", "kind", "dominant_hand", "recorded_at", "resolution", "frames", "motion"):
        assert k in raw
    h = raw["frames"][0]["hands"][0]
    assert {"handedness", "score", "landmarks", "orientation"} <= set(h) and len(h["landmarks"]) == 21
    rec = dio.load_recording(p)
    assert rec["recording_id"].startswith("P01/A/") and len(rec["frames"]) == len(frames)
    assert np.allclose(rec["frames"][0].hands[0].landmarks, frames[0].hands[0].landmarks, atol=1e-4)


def test_split_is_participant_independent_with_three_or_more_people():
    P = np.array(["P1"] * 10 + ["P2"] * 10 + ["P3"] * 10 + ["P4"] * 10 + ["P5"] * 10)
    y = np.array(list("AB") * 25); R = np.array([f"r{i}" for i in range(50)])
    sp, mode = split_indices(y, P, R)
    assert mode == "participant-independent"
    sets = {k: set(P[v]) for k, v in sp.items()}
    assert not (sets["train"] & sets["test"]) and not (sets["train"] & sets["val"]) and not (sets["val"] & sets["test"])
    assert all(len(v) for v in sp.values())


def test_split_never_splits_one_recording_across_sets():
    P = np.array(["P1"] * 60); y = np.array(["A"] * 30 + ["B"] * 30)
    R = np.array([f"r{i // 6}" for i in range(60)])                  # 10 recordings x 6 frames
    sp, mode = split_indices(y, P, R)
    assert "NOT participant-independent" in mode
    owner = {}
    for k, ix in sp.items():
        for r in set(R[ix]):
            assert owner.setdefault(r, k) == k


def synthetic_dataset(root):
    rng = np.random.default_rng(0)
    for pid in ("P1", "P2", "P3", "P4"):
        for lab, shape in (("A", 0.0), ("B", 0.08), ("C", -0.08)):
            for _ in range(3):
                fr = [frame(i / 30, 0.5 + rng.normal(0, .003), 0.5, shape=shape + rng.normal(0, .004)) for i in range(20)]
                dio.save_recording(pid, lab, "static", fr, "Right", root=root)
        for lab, pts in (("HELP", [(0, 0), (6, 0), (0, 0)]), ("WANT", [(0, 0), (0, 6), (0, 0)])):
            for _ in range(3):
                fr = path_frames(0.0, pts)
                dio.save_recording(pid, lab, "dynamic", fr, "Right", root=root)


def test_preprocess_train_save_load_predict(tmp_path, monkeypatch):
    import dataset.preprocess as pre
    import dataset.train as tr
    from recognition.classifier import DynamicClassifier, ModelUnavailable, StaticClassifier
    raw, proc, models = tmp_path / "raw", tmp_path / "proc", tmp_path / "models"
    synthetic_dataset(raw)
    for mod in (pre, tr):
        monkeypatch.setattr(mod, "PROCESSED_DIR", proc)
    monkeypatch.setattr(tr, "MODELS_DIR", models)
    monkeypatch.setattr(sys, "argv", ["preprocess", "--raw", str(raw)])
    pre.main()
    assert (proc / "static.npz").exists() and (proc / "dynamic.npz").exists()
    for target in ("static", "dynamic"):
        monkeypatch.setattr(sys, "argv", ["train", "--target", target])
        assert tr.main() == 0
        m = json.loads((models / f"{target}_metrics.json").read_text())
        assert m["split_mode"] == "participant-independent" and "test" in m["splits"]
        assert (models / f"{target}_confusion_test.png").exists() and (models / f"{target}_report_test.txt").exists()
    sm = StaticClassifier.load(models / "static_svm.joblib")
    label, conf = sm.predict_hand(hand(shape=0.08))
    assert label == "B" and 0 <= conf <= 1
    dm = DynamicClassifier.load(models / "dynamic_svm.joblib")
    assert dm.predict_clip(path_frames(0.0, [(0, 0), (6, 0), (0, 0)]))[0] == "HELP"
    with pytest.raises(ModelUnavailable):
        StaticClassifier.load(tmp_path / "missing.joblib")
    with pytest.raises(ModelUnavailable):
        StaticClassifier.load(models / "dynamic_svm.joblib")           # wrong kind


def test_training_without_data_reports_clearly(tmp_path, monkeypatch, capsys):
    import dataset.train as tr
    monkeypatch.setattr(tr, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", "--target", "static"])
    assert tr.main() == 1 and "not found" in capsys.readouterr().out
