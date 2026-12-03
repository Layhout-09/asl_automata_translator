"""Configuration loading. All tunable values live in ``config/*.json``."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
DIAGRAM_DIR = ROOT / "diagrams" / "output"


def _load(name: str) -> Dict[str, Any]:
    with open(CONFIG_DIR / name, encoding="utf-8") as fh:
        return json.load(fh)


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_settings() -> Dict[str, Any]:
    """settings.json, optionally overridden section-by-section by settings.local.json."""
    s = _load("settings.json")
    local = CONFIG_DIR / "settings.local.json"
    if local.exists():
        with open(local, encoding="utf-8") as fh:
            s = _merge(s, json.load(fh))
    return s


def load_vocabulary() -> List[Dict[str, Any]]:
    return _load("vocabulary.json")["signs"]


def load_phrases() -> List[Dict[str, Any]]:
    return _load("phrases.json")["phrases"]


def load_alphabet() -> List[Dict[str, Any]]:
    return _load("alphabet.json")["letters"]


def resolve(path: str) -> Path:
    """Resolve a settings path relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
