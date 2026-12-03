"""Label sets. Letters come from config/alphabet.json, signs from config/vocabulary.json."""
from __future__ import annotations

from typing import List

from core.config import load_alphabet, load_vocabulary

ALPHABET: List[str] = [e["letter"] for e in load_alphabet()]
DYNAMIC_LETTERS: List[str] = [e["letter"] for e in load_alphabet() if e["kind"] == "dynamic"]
STATIC_LETTERS: List[str] = [L for L in ALPHABET if L not in DYNAMIC_LETTERS]
VOCABULARY: List[str] = [v["id"] for v in load_vocabulary()]
IDLE_LABEL = "_IDLE"
