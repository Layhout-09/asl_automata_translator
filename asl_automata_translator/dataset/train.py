"""Train and evaluate a model: python -m dataset.train --target static|dynamic

Split policy (recorded in the metrics file):
  >= 3 participants : participant-independent train/val/test (whole people held out)
  < 3 participants  : per-label split by RECORDING (never by frame) - NOT participant
                      independent, so the test score will be optimistic. The report says so.
Nothing is fabricated: every number written comes from the held-out data.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from core.config import MODELS_DIR, PROCESSED_DIR
from recognition.classifier import DynamicClassifier, StaticClassifier, make_svm


def split_indices(y: np.ndarray, participants: np.ndarray, recordings: np.ndarray, seed: int = 0
                  ) -> Tuple[Dict[str, np.ndarray], str]:
    rng = np.random.default_rng(seed)
    people = sorted(set(participants))
    idx = np.arange(len(y))
    if len(people) >= 3:
        rng.shuffle(people)
        n = len(people)
        n_test = max(1, round(n * 0.2)); n_val = max(1, round(n * 0.2))
        groups = {"test": people[:n_test], "val": people[n_test:n_test + n_val], "train": people[n_test + n_val:]}
        return {k: idx[np.isin(participants, v)] for k, v in groups.items()}, "participant-independent"
    out = {"train": [], "val": [], "test": []}
    for lab in sorted(set(y)):
        recs = sorted(set(recordings[y == lab]))
        rng.shuffle(recs)
        if len(recs) >= 3:
            n_te = max(1, round(len(recs) * 0.2)); n_va = max(1, round(len(recs) * 0.2))
            parts = {"test": recs[:n_te], "val": recs[n_te:n_te + n_va], "train": recs[n_te + n_va:]}
        else:
            parts = {"train": recs, "val": [], "test": []}
        for k, v in parts.items():
            out[k].extend(idx[(y == lab) & np.isin(recordings, v)].tolist())
    return {k: np.array(sorted(v), dtype=int) for k, v in out.items()}, "recording-level (NOT participant-independent)"


def plot_cm(cm, labels, title, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(5, n * 0.45), max(4, n * 0.4)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    if n <= 20:
        for i in range(n):
            for j in range(n):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["static", "dynamic"], required=True)
    ap.add_argument("--C", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    f = PROCESSED_DIR / f"{a.target}.npz"
    if not f.exists():
        print(f"{f} not found. Record data (dataset.collect) and run dataset.preprocess first.")
        return 1
    d = np.load(f, allow_pickle=False)
    X, y, P, R = d["X"], d["y"].astype(str), d["participants"].astype(str), d["recordings"].astype(str)
    if len(set(y)) < 2:
        print("Need at least 2 classes to train."); return 1
    split, mode = split_indices(y, P, R, a.seed)
    tr, va, te = split["train"], split["val"], split["test"]
    print(f"split mode: {mode}\n  train={len(tr)} val={len(va)} test={len(te)} samples")
    if len(tr) == 0 or len(set(y[tr])) < 2:
        print("Not enough training data after splitting."); return 1
    pipe = make_svm(a.C).fit(X[tr], y[tr])
    metrics: Dict = {"target": a.target, "split_mode": mode, "seed": a.seed, "C": a.C,
                     "trained_at": datetime.now().isoformat(timespec="seconds"),
                     "counts": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
                     "participants": {k: sorted(set(P[v])) for k, v in split.items()}, "splits": {}}
    MODELS_DIR.mkdir(exist_ok=True)
    for name, ix in (("val", va), ("test", te)):
        if len(ix) == 0:
            print(f"  [{name}] empty - not evaluated"); continue
        pred = pipe.predict(X[ix])
        labels = sorted(set(y[ix]) | set(pred))
        rep = classification_report(y[ix], pred, labels=labels, output_dict=True, zero_division=0)
        metrics["splits"][name] = {"accuracy": float(accuracy_score(y[ix], pred)),
                                   "macro_f1": float(f1_score(y[ix], pred, average="macro", zero_division=0)),
                                   "per_class": {k: v for k, v in rep.items() if k in labels}}
        cm = confusion_matrix(y[ix], pred, labels=labels)
        plot_cm(cm, labels, f"{a.target} {name} confusion matrix", MODELS_DIR / f"{a.target}_confusion_{name}.png")
        text = classification_report(y[ix], pred, labels=labels, zero_division=0)
        (MODELS_DIR / f"{a.target}_report_{name}.txt").write_text(text, encoding="utf-8")
        print(f"\n[{name}] accuracy={metrics['splits'][name]['accuracy']:.3f} macro-F1={metrics['splits'][name]['macro_f1']:.3f}\n{text}")
    meta = json.loads((PROCESSED_DIR / "meta.json").read_text()) if (PROCESSED_DIR / "meta.json").exists() else {}
    cls = StaticClassifier if a.target == "static" else DynamicClassifier
    model = cls(pipe, [str(c) for c in pipe.classes_], {**meta, "split_mode": mode, "trained_at": metrics["trained_at"]})
    model.save(MODELS_DIR / f"{a.target}_svm.joblib")
    manifest = {k: sorted(set(R[v])) for k, v in split.items()}
    (MODELS_DIR / f"{a.target}_split.json").write_text(json.dumps(manifest, indent=1))
    (MODELS_DIR / f"{a.target}_metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"\nSaved {MODELS_DIR / (a.target + '_svm.joblib')} and metrics/confusion matrices in models/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
