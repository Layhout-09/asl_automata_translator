"""Offline end-to-end benchmark on HELD-OUT recordings: python -m evaluation.benchmark

Replays recorded landmark clips through the full pipeline (segmentation + classifier +
automata + FST) with their recorded timestamps and measures:
  * letter / sign accuracy        (exactly one correct commit per clip)
  * J / Z accuracy                (trajectory automata)
  * phrase accuracy               (held-out sign clips concatenated with gaps)
  * false-trigger rate            (commits per minute on '_IDLE' recordings)
  * decision latency              (recording time from first hand frame to commit)
  * processing time per frame     (wall-clock ms for pipeline.process)
Everything is computed from your data; with no data the script says so and writes nothing.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np

from core.config import MODELS_DIR, RAW_DIR, load_phrases, load_settings, load_vocabulary
from core.types import HandFrame
from dataset.io import iter_recordings
from recognition.classifier import DynamicClassifier, ModelUnavailable, StaticClassifier
from recognition.labels import DYNAMIC_LETTERS, IDLE_LABEL
from translation.pipeline import TranslationPipeline

RESULTS = Path(__file__).parent / "results"


def pad(frames: List[HandFrame], gap_s: float = 1.0, fps: float = 30.0) -> List[HandFrame]:
    t = frames[-1].t
    return list(frames) + [HandFrame(t + (i + 1) / fps, []) for i in range(int(gap_s * fps))]


def shift(frames: List[HandFrame], t0: float) -> List[HandFrame]:
    return [HandFrame(f.t - frames[0].t + t0, f.hands) for f in frames]


def replay(pipe: TranslationPipeline, frames: List[HandFrame], timings: List[float]) -> List[tuple]:
    commits = []
    first_hand = next((f.t for f in frames if f.hands), None)
    for f in frames:
        t0 = time.perf_counter()
        u = pipe.process(f)
        timings.append((time.perf_counter() - t0) * 1000)
        if u.commit:
            commits.append((u.commit, f.t - first_hand if first_hand is not None else 0.0))
    return commits


def load_model(cls, name):
    try:
        return cls.load(MODELS_DIR / f"{name}_svm.joblib")
    except ModelUnavailable as exc:
        print(f"[skip] {exc}")
        return None


def summarize(lat: List[float]) -> Dict:
    return {"n": len(lat), "mean_s": float(np.mean(lat)), "p95_s": float(np.percentile(lat, 95))} if lat else {"n": 0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--phrase-trials", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    st, vocab, phrases = load_settings(), load_vocabulary(), load_phrases()
    smodel, dmodel = load_model(StaticClassifier, "static"), load_model(DynamicClassifier, "dynamic")
    held = {}
    for n in ("static", "dynamic"):
        p = MODELS_DIR / f"{n}_split.json"
        held[n] = set(json.loads(p.read_text())[a.split]) if p.exists() else set()
    recs = list(iter_recordings(RAW_DIR))
    if not recs:
        print("No recordings in data/raw - nothing to benchmark."); return 1
    out: Dict = {"created": datetime.now().isoformat(timespec="seconds"), "split": a.split, "measured": True}
    timings: List[float] = []

    def fresh(mode):
        p = TranslationPipeline(st, vocab, phrases, smodel, dmodel); p.set_mode(mode); return p

    # --- static letters
    res = {"n": 0, "correct": 0, "extra_commits": 0, "latency": [], "confusions": {}}
    for r in recs:
        if r["kind"] == "static" and smodel and r["recording_id"] in held["static"]:
            c = replay(fresh("alphabet"), pad(r["frames"]), timings)
            res["n"] += 1
            ok = len(c) >= 1 and c[0][0] == r["label"]
            res["correct"] += ok
            res["extra_commits"] += max(0, len(c) - 1)
            if c:
                res["latency"].append(c[0][1])
            if not ok:
                res["confusions"][f"{r['label']}->{c[0][0] if c else 'none'}"] = res["confusions"].get(f"{r['label']}->{c[0][0] if c else 'none'}", 0) + 1
    out["static_letters"] = {**{k: v for k, v in res.items() if k != "latency"}, "accuracy": res["correct"] / res["n"] if res["n"] else None,
                             "latency": summarize(res["latency"])}
    # --- J / Z
    res = {"n": 0, "correct": 0}
    for r in recs:
        if r["kind"] == "dynamic" and r["label"] in DYNAMIC_LETTERS:
            c = replay(fresh("alphabet"), pad(r["frames"]), timings)
            res["n"] += 1
            res["correct"] += int(len(c) >= 1 and c[0][0] == r["label"])
    out["dynamic_letters_JZ"] = {**res, "accuracy": res["correct"] / res["n"] if res["n"] else None,
                                 "note": "uses all recorded J/Z clips (trajectory automata need no training, so no split)"}
    # --- vocabulary signs
    res = {"n": 0, "correct": 0, "extra_commits": 0, "latency": []}
    clips: Dict[str, List[List[HandFrame]]] = {}
    for r in recs:
        if r["kind"] == "dynamic" and r["label"] not in DYNAMIC_LETTERS and r["recording_id"] in held["dynamic"] and dmodel:
            clips.setdefault(r["label"], []).append(r["frames"])
            c = replay(fresh("vocabulary"), pad(r["frames"]), timings)
            res["n"] += 1
            res["correct"] += int(len(c) >= 1 and c[0][0] == r["label"])
            res["extra_commits"] += max(0, len(c) - 1)
            if c:
                res["latency"].append(c[0][1])
    out["vocabulary_signs"] = {**{k: v for k, v in res.items() if k != "latency"},
                               "accuracy": res["correct"] / res["n"] if res["n"] else None, "latency": summarize(res["latency"])}
    # --- phrases built from held-out sign clips
    pr = {"n": 0, "correct": 0, "skipped_missing_clips": []}
    for ph in phrases:
        if not all(t in clips for t in ph["gloss"]):
            pr["skipped_missing_clips"].append(ph["id"]); continue
        for _ in range(a.phrase_trials):
            t0, seq = 0.0, []
            for tok in ph["gloss"]:
                seg = shift(random.choice(clips[tok]), t0)
                seq += pad(seg, 1.0); t0 = seq[-1].t + 1 / 30
            pipe = fresh("phrase"); replay(pipe, seq, timings)
            pipe.finish_sentence()
            pr["n"] += 1
            pr["correct"] += int(bool(pipe.history) and pipe.history[-1]["english"] == ph["english"])
    out["phrases"] = {**pr, "accuracy": pr["correct"] / pr["n"] if pr["n"] else None}
    # --- false triggers on idle recordings
    ft = {}
    for mode in ("alphabet", "vocabulary", "phrase"):
        n_commit, minutes = 0, 0.0
        for r in recs:
            if r["kind"] == "idle":
                n_commit += len(replay(fresh(mode), pad(r["frames"]), timings))
                minutes += r["duration_s"] / 60
        ft[mode] = {"commits": n_commit, "minutes": round(minutes, 3),
                    "false_triggers_per_min": (n_commit / minutes) if minutes else None}
    out["false_triggers"] = ft
    out["processing_ms_per_frame"] = ({"mean": float(np.mean(timings)), "p95": float(np.percentile(timings, 95)), "frames": len(timings)}
                                      if timings else None)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"benchmark_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)); print(f"\nSaved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
