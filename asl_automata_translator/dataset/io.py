"""Raw dataset storage: data/raw/<participant>/<label>/<recording>.json"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

from core.config import RAW_DIR
from core.types import HandFrame
from detection.features import orientation_vectors, normalize_landmarks, select_hand, wrist_speed

SCHEMA = 1


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]", "_", name)


def save_recording(participant: str, label: str, kind: str, frames: Sequence[HandFrame], dominant: str = "Right",
                   resolution=(640, 480), camera_index: int = 0, notes: str = "", root: Path = RAW_DIR) -> Path:
    """kind: static | dynamic | idle. Stores landmarks, handedness, orientation and motion."""
    d = Path(root) / safe(participant) / safe(label)
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    frames_out = []
    for f in frames:
        item = f.to_dict()
        for h_json, h in zip(item["hands"], f.hands):
            o = orientation_vectors(normalize_landmarks(h.landmarks))
            h_json["orientation"] = {"palm_normal": [round(float(x), 4) for x in o[:3]],
                                     "direction": [round(float(x), 4) for x in o[3:]]}
        frames_out.append(item)
    motion = [{"t": round(f.t, 4), "wrist_speed_palms_per_s": round(wrist_speed(frames[i - 1], f), 3) if i else 0.0}
              for i, f in enumerate(frames)]
    dur = frames[-1].t - frames[0].t if len(frames) > 1 else 0.0
    doc = {"schema": SCHEMA, "participant_id": participant, "label": label, "kind": kind,
           "dominant_hand": dominant, "recorded_at": datetime.now().isoformat(timespec="seconds"),
           "n_frames": len(frames), "duration_s": round(dur, 3),
           "fps_estimate": round((len(frames) - 1) / dur, 2) if dur > 0 else None,
           "resolution": list(resolution), "camera_index": camera_index, "notes": notes,
           "frames": frames_out, "motion": motion}
    path = d / f"{stamp}.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def load_recording(path: Path) -> Dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    doc["frames"] = [HandFrame.from_dict(f) for f in doc["frames"]]
    doc["path"] = str(path)
    doc["recording_id"] = f"{doc['participant_id']}/{doc['label']}/{Path(path).stem}"
    return doc


def iter_recordings(root: Path = RAW_DIR) -> Iterator[Dict]:
    for p in sorted(Path(root).glob("*/*/*.json")):
        try:
            yield load_recording(p)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] skipping unreadable recording {p}: {exc}")
