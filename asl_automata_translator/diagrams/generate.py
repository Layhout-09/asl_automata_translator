"""Generate every required diagram from the REAL automaton objects:
python -m diagrams.generate   ->  diagrams/output/*.dot|png|svg + transition tables."""
from __future__ import annotations

from core.config import DIAGRAM_DIR, load_phrases, load_vocabulary
from automata.models import (build_dictionary_dfa, build_fingerspelling_dfa, build_fingerspelling_fst,
                             build_gesture_lifecycle_dfa, build_gloss_fst, build_phrase_dfa, build_phrase_fst,
                             build_sentence_dfa, build_trajectory_nfa, build_trajectory_recognizers)
from .render import render


def main() -> None:
    vocab, phrases = load_vocabulary(), load_phrases()
    pres, pnfa = build_phrase_dfa(phrases)
    z = build_trajectory_recognizers(["Z", "J"])
    items = {
        "01_alphabet_fingerspelling_dfa": build_fingerspelling_dfa(),
        "02_alphabet_fingerspelling_fst": build_fingerspelling_fst(),
        "03_vocabulary_gesture_lifecycle_dfa": build_gesture_lifecycle_dfa(),
        "04_vocabulary_sentence_dfa": build_sentence_dfa([v["id"] for v in vocab]),
        "05_nfa_alternative_patterns_Z": build_trajectory_nfa("Z"),
        "06_nfa_to_dfa_Z": z["Z"].dfa,
        "07_nfa_alternative_patterns_J": build_trajectory_nfa("J"),
        "08_nfa_to_dfa_J": z["J"].dfa,
        "09_fst_gloss_translation": build_gloss_fst(vocab),
        "10_fst_phrase_translation": build_phrase_fst(phrases),
        "11_phrase_nfa": pnfa,
        "12_phrase_dfa": pres.dfa,
    }
    DIAGRAM_DIR.mkdir(parents=True, exist_ok=True)
    for name, auto in items.items():
        files = render(auto.to_dot(highlight=[]), DIAGRAM_DIR / name)
        (DIAGRAM_DIR / f"{name}_table.txt").write_text(auto.format_table(), encoding="utf-8")
        print(f"{name}: {', '.join(f.suffix for f in files)}")
    (DIAGRAM_DIR / "phrase_dfa_state_map.txt").write_text(pres.format_mapping(), encoding="utf-8")
    (DIAGRAM_DIR / "Z_subset_construction_steps.txt").write_text(z["Z"].format_steps(), encoding="utf-8")
    print(f"Written to {DIAGRAM_DIR}")


if __name__ == "__main__":
    main()
