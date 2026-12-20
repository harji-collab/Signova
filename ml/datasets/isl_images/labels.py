"""Folder name <-> SIGNOVA gloss mapping for alphabet / number datasets.

Letters use SIGNOVA's fingerspelling convention FS_<L> (also used for sign-video assets), so a
fingerspelled "I" never collides with the word sign I (pronoun). Gloss ids must start with a
letter, so digits become NUM_<d>.
`ml.vocabulary.char_of` gives the character a confirmed token contributes to a spelled word.
"""
from __future__ import annotations

import re
from pathlib import Path

from ml.vocabulary import char_of

ROOT = Path(__file__).resolve().parents[3]
WORK_DIR = ROOT / "data" / "isl_images"          # git-ignored (data/)
IMPORTS_DIR = ROOT / "data" / "image_datasets"  # datasets imported via the Training Studio / importer CLI
REPORT_DIR = ROOT / "docs" / "reports" / "isl_images"

_LETTER = re.compile(r"^[A-Z]$")
_DIGIT = re.compile(r"^[0-9]$")


def folder_to_gloss(name: str) -> str | None:
    n = name.strip().upper()
    if _LETTER.match(n):
        return f"FS_{n}"
    if _DIGIT.match(n):
        return f"NUM_{n}"
    return None


def is_character_gloss(gloss: str) -> bool:
    return char_of(gloss) is not None
