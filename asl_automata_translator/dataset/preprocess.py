"""Raw recordings -> feature matrices: python -m dataset.preprocess"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from core.config import PROCESSED_DIR, RAW_DIR, load_settings
from detection.features import select_hand, static_features
from recognition.clip import clip_feature_vector
from recognition.labels import DYNAMIC_LETTERS, IDLE_LABEL
from .io import iter_recordings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW_DIR))
    a = ap.parse_args()
    st = load_settings()["dynamic_segmentation"]
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sx, sy, sp, sr = [], [], [], []
    dx, dy, dp, dr = [], [], [], []
    for r in iter_recordings(a.raw):
        if r["kind"] == "static":
            for f in r["frames"]:
                h = select_hand(f, r["dominant_hand"])
                if h is not None:
                    sx.append(static_features(h)); sy.append(r["label"]); sp.append(r["participant_id"]); sr.append(r["recording_id"])
        elif r["kind"] == "idle":
            # rest / non-sign activity becomes an explicit _IDLE class so the models can say "no sign"
            for i, f in enumerate(r["frames"]):
                h = select_hand(f, r["dominant_hand"])
                if h is not None and i % 3 == 0:
                    sx.append(static_features(h)); sy.append(IDLE_LABEL); sp.append(r["participant_id"]); sr.append(r["recording_id"])
            fr, k = r["frames"], 0
            while fr:
                win = [f for f in fr if f.t - fr[0].t < 2.0]
                fr = fr[len(win):]
                v = clip_feature_vector(win, r["dominant_hand"], st["motion_threshold"], st["resample_points"]) if len(win) > 10 else None
                if v is not None:
                    dx.append(v); dy.append(IDLE_LABEL); dp.append(r["participant_id"]); dr.append(f"{r['recording_id']}#{k}"); k += 1
        elif r["kind"] == "dynamic":
            v = clip_feature_vector(r["frames"], r["dominant_hand"], st["motion_threshold"], st["resample_points"])
            if v is not None:
                dx.append(v); dy.append(r["label"]); dp.append(r["participant_id"]); dr.append(r["recording_id"])
    for name, X, y, p, rid in (("static", sx, sy, sp, sr), ("dynamic", dx, dy, dp, dr)):
        if not X:
            print(f"[{name}] no data - nothing written")
            continue
        np.savez_compressed(PROCESSED_DIR / f"{name}.npz", X=np.stack(X), y=np.array(y), participants=np.array(p),
                            recordings=np.array(rid))
        print(f"[{name}] {len(X)} samples, {len(set(y))} classes, {len(set(p))} participants "
              f"-> {PROCESSED_DIR / (name + '.npz')}")
        print("   per class:", dict(sorted(Counter(y).items())))
    (PROCESSED_DIR / "meta.json").write_text(json.dumps({"motion_threshold": st["motion_threshold"],
                                                         "n_points": st["resample_points"]}), encoding="utf-8")


if __name__ == "__main__":
    main()
