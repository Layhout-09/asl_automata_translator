"""Show what has been recorded and what is still missing: python -m dataset.inventory"""
from __future__ import annotations

from collections import defaultdict

from core.config import RAW_DIR
from recognition.labels import DYNAMIC_LETTERS, STATIC_LETTERS, VOCABULARY
from .io import iter_recordings

RECOMMENDED = {"static": 10, "dynamic": 10}


def main() -> None:
    counts = defaultdict(lambda: defaultdict(int))   # label -> participant -> n
    kinds = {}
    n = 0
    for r in iter_recordings(RAW_DIR):
        counts[r["label"]][r["participant_id"]] += 1
        kinds[r["label"]] = r["kind"]
        n += 1
    print(f"{n} recordings, participants: {sorted({p for c in counts.values() for p in c})}")
    expected = [(L, "static") for L in STATIC_LETTERS] + [(L, "dynamic") for L in DYNAMIC_LETTERS] + [(v, "dynamic") for v in VOCABULARY]
    missing = []
    print(f"\n{'label':<12}{'kind':<9}{'clips':>6}  participants")
    for label, kind in expected:
        total = sum(counts[label].values())
        print(f"{label:<12}{kind:<9}{total:>6}  {dict(counts[label])}")
        if total < RECOMMENDED[kind]:
            missing.append(f"{label} ({total}/{RECOMMENDED[kind]})")
    print("\nBelow the recommended minimum per class:" if missing else "\nAll labels meet the recommended minimum.")
    if missing:
        print("  " + ", ".join(missing))
    print("Recommended: >= 3 participants (so train/val/test can be split by person) and >= 10 clips per label per participant.")


if __name__ == "__main__":
    main()
