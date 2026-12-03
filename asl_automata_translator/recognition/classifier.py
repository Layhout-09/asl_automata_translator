"""Scikit-learn classifiers wrapped with metadata. Models are saved with Joblib.

StaticClassifier  : one frame, one hand        -> letter (A-Z without J, Z)
DynamicClassifier : a whole gesture clip       -> vocabulary sign (and optionally J/Z)
Both are standardise + RBF-SVM pipelines with probability estimates. Nothing is
bundled: you must record data and run dataset/train.py to create the .joblib files.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core.types import HandFrame, HandObservation
from detection.features import static_features
from .clip import clip_feature_vector


class ModelUnavailable(RuntimeError):
    pass


def make_svm(C: float = 10.0) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()),
                     ("svm", SVC(kernel="rbf", C=C, gamma="scale", probability=True, random_state=0))])


class _Base:
    kind = "base"

    def __init__(self, pipeline: Pipeline, labels: Sequence[str], meta: Optional[Dict] = None) -> None:
        self.pipeline = pipeline
        self.labels: List[str] = list(labels)
        self.meta: Dict = dict(meta or {})

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.meta.setdefault("saved_at", datetime.now().isoformat(timespec="seconds"))
        joblib.dump({"kind": self.kind, "pipeline": self.pipeline, "labels": self.labels, "meta": self.meta}, path)

    @classmethod
    def load(cls, path: Path):
        path = Path(path)
        if not path.exists():
            raise ModelUnavailable(f"Model file not found: {path}. Record data and train it first (see docs/DATA_COLLECTION_GUIDE.md).")
        try:
            blob = joblib.load(path)
        except Exception as exc:  # noqa: BLE001
            raise ModelUnavailable(f"Could not read {path}: {exc}") from exc
        if blob.get("kind") != cls.kind:
            raise ModelUnavailable(f"{path} is a '{blob.get('kind')}' model, expected '{cls.kind}'")
        return cls(blob["pipeline"], blob["labels"], blob.get("meta"))

    def _proba(self, x: np.ndarray) -> Tuple[str, float]:
        p = self.pipeline.predict_proba(x.reshape(1, -1))[0]
        i = int(np.argmax(p))
        return str(self.pipeline.classes_[i]), float(p[i])


class StaticClassifier(_Base):
    kind = "static"

    def predict_hand(self, hand: HandObservation) -> Tuple[str, float]:
        return self._proba(static_features(hand))


class DynamicClassifier(_Base):
    kind = "dynamic"

    def predict_clip(self, frames: Sequence[HandFrame], dominant: Optional[str] = None) -> Tuple[Optional[str], float]:
        thr = self.meta.get("motion_threshold", 1.5)
        n = self.meta.get("n_points", 16)
        vec = clip_feature_vector(frames, dominant or self.meta.get("dominant", "Right"), thr, n)
        if vec is None:
            return None, 0.0
        return self._proba(vec)
