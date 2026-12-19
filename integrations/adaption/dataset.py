"""Local dataset quality pipeline for gloss -> natural-language adaptation data.

Runs entirely offline. Steps: validation (glosses in vocabulary, non-empty, length bounds),
normalization, exact + normalized-text deduplication, train / held-out separation (the
held-out set is never exported for upload, so it stays a clean evaluation set), JSONL export
in prompt/completion format (the column names the Adaption SDK maps via column_mapping).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

LANG_NAMES = {"en": "English", "ta": "Tamil"}
MAX_TEXT_CHARS = 400


@dataclass
class Example:
    glosses: list[str]
    target_language: str
    text: str
    split: str
    origin: str
    consent: bool


def build_prompt(glosses: list[str], target_language: str) -> str:
    return (f"Convert these confirmed Indian Sign Language glosses into one natural "
            f"{LANG_NAMES.get(target_language, target_language)} sentence without adding facts: "
            + " ".join(glosses))


def quality_pipeline(examples: Iterable[Example], known_glosses: set[str]) -> dict:
    kept: list[Example] = []
    rejected: list[dict] = []
    seen: set[tuple] = set()
    for ex in examples:
        text = re.sub(r"\s+", " ", ex.text).strip()
        reason = None
        if not ex.glosses:
            reason = "empty gloss sequence"
        elif any(g not in known_glosses for g in ex.glosses):
            reason = "gloss not in vocabulary"
        elif not text:
            reason = "empty text"
        elif len(text) > MAX_TEXT_CHARS:
            reason = "text too long"
        elif ex.origin == "correction" and not ex.consent:
            reason = "no adaptation consent"
        key = (tuple(ex.glosses), ex.target_language, text.lower())
        if reason is None and key in seen:
            reason = "duplicate"
        if reason:
            rejected.append({"glosses": ex.glosses, "reason": reason})
            continue
        seen.add(key)
        kept.append(Example(ex.glosses, ex.target_language, text, ex.split, ex.origin, ex.consent))
    train = [e for e in kept if e.split == "train"]
    heldout = [e for e in kept if e.split == "heldout"]
    # leakage guard: a gloss sequence that appears in held-out must not appear in train
    held_keys = {(tuple(e.glosses), e.target_language) for e in heldout}
    leaked = [e for e in train if (tuple(e.glosses), e.target_language) in held_keys]
    train = [e for e in train if (tuple(e.glosses), e.target_language) not in held_keys]
    for e in leaked:
        rejected.append({"glosses": e.glosses, "reason": "overlaps held-out set (removed from train)"})
    return {"train": train, "heldout": heldout, "rejected": rejected}


def write_jsonl(examples: list[Example], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for e in examples:
            fh.write(json.dumps({"prompt": build_prompt(e.glosses, e.target_language), "completion": e.text,
                                 "glosses": " ".join(e.glosses), "language": e.target_language},
                                ensure_ascii=False) + "\n")
    return len(examples)
