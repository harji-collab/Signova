"""Configurable, validation-gated Indian Sign Language vocabulary.

The vocabulary file (ml/datasets/vocabulary.json by default) is the contract for which signs
the system may record, train, recognize and render. Every entry carries a validation record.
In strict mode (default) only entries with status "validated" are usable anywhere; this
prevents the system from ever presenting an unverified sign as correct ISL.

The shipped file contains CANDIDATE glosses with status "unvalidated": the English meanings
are common communication words, but the sign forms must be verified by a qualified ISL
signer or against an authoritative reference (e.g. the ISLRTC ISL dictionary) before use.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from ml.fsutil import replace_with_retry
NONE_LABEL = "_NONE"  # reserved: "no sign / resting hands" class, never emitted as a token
SPACE_TOKEN = "_SPACE"  # reserved: word break between fingerspelled letters / numbers (buffer only)
GLOSS_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,39}$")
_LETTER_RE = re.compile(r"^FS_([A-Z])$")
_NUM_RE = re.compile(r"^NUM_([0-9])$")
SPELLED_PREFIX = "SPELLED_"


def char_of(gloss: str) -> str | None:
    """Fingerspelled letter ("FS_A".."FS_Z") or number ("NUM_0".."NUM_9") gloss -> its character, else None."""
    m = _LETTER_RE.match(gloss) or _NUM_RE.match(gloss)
    return m.group(1) if m else None


def compose(glosses: list[str]) -> list[tuple[str, str | None]]:
    """Group consecutive letter/number tokens into spelled words.

    Returns units: (gloss, None) for word signs, (SPELLED_<TEXT>, "<TEXT>") for a fingerspelled
    run. SPACE_TOKEN ends a run and is not rendered; NONE_LABEL is dropped.
        ["FS_H","FS_I",_SPACE,"NUM_2","THANK_YOU"] -> [("SPELLED_HI","HI"), ("SPELLED_2","2"), ("THANK_YOU",None)]
    """
    units: list[tuple[str, str | None]] = []
    run = ""
    for g in glosses:
        c = char_of(g)
        if c is not None:
            run += c
            continue
        if run:
            units.append((SPELLED_PREFIX + run, run))
            run = ""
        if g not in (SPACE_TOKEN, NONE_LABEL):
            units.append((g, None))
    if run:
        units.append((SPELLED_PREFIX + run, run))
    return units


def preview_text(glosses: list[str]) -> str:
    return " ".join(text if text is not None else g for g, text in compose(glosses))

ValidationStatus = Literal["unvalidated", "validated", "rejected"]


class ValidationRecord(BaseModel):
    status: ValidationStatus = "unvalidated"
    validated_by: Optional[str] = None
    reference: Optional[str] = None  # e.g. dictionary URL / video id used for verification
    validated_at: Optional[str] = None
    notes: Optional[str] = None


class VocabularyEntry(BaseModel):
    gloss: str = Field(description="Uppercase gloss id, e.g. THANK_YOU")
    english: str = Field(description="English meaning used for text rendering")
    tamil: Optional[str] = Field(default=None, description="Tamil rendering of the meaning (review required)")
    english_synonyms: list[str] = Field(default_factory=list)
    tamil_synonyms: list[str] = Field(default_factory=list)
    category: Optional[str] = None
    motion: Optional[Literal["static", "dynamic"]] = Field(
        default=None, description="Set during validation: held handshape (static) or movement (dynamic)"
    )
    hands: Optional[Literal["one", "two"]] = None
    uses_face: Optional[bool] = None
    speech: Optional[str] = Field(
        default=None, max_length=120,
        description="Exact English sentence spoken when this sign is recognised in Sign to Voice "
                    "(only for validated signs; None = never spoken automatically)")
    validation: ValidationRecord = Field(default_factory=ValidationRecord)

    @field_validator("gloss")
    @classmethod
    def _gloss_format(cls, v: str) -> str:
        if not GLOSS_RE.match(v):
            raise ValueError("gloss must be UPPER_SNAKE_CASE, 1-40 chars, starting with a letter")
        return v

    @property
    def is_validated(self) -> bool:
        return self.validation.status == "validated"


class VocabularyFile(BaseModel):
    name: str = "SIGNOVA ISL core vocabulary"
    sign_language: str = "ISL"
    version: int = 1
    notice: str = ""
    entries: list[VocabularyEntry]


class Vocabulary:
    def __init__(self, path: Path, strict: bool = True):
        self.path = Path(path)
        self.strict = strict
        self._lock = threading.RLock()
        self._mtime: float | None = None
        self._data: VocabularyFile | None = None

    # ---- loading -------------------------------------------------------------------------
    def _load(self) -> VocabularyFile:
        with self._lock:
            mtime = self.path.stat().st_mtime if self.path.exists() else None
            if self._data is None or mtime != self._mtime:
                if mtime is None:
                    raise FileNotFoundError(f"Vocabulary file not found: {self.path}")
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                data = VocabularyFile.model_validate(raw)
                glosses = [e.gloss for e in data.entries]
                if len(glosses) != len(set(glosses)):
                    raise ValueError("Duplicate gloss in vocabulary file")
                self._data, self._mtime = data, mtime
            return self._data

    @property
    def data(self) -> VocabularyFile:
        return self._load()

    def entries(self) -> list[VocabularyEntry]:
        return list(self._load().entries)

    def get(self, gloss: str) -> VocabularyEntry | None:
        for e in self._load().entries:
            if e.gloss == gloss:
                return e
        return None

    def is_usable(self, gloss: str) -> bool:
        """May this gloss be recorded / trained / recognized / rendered?"""
        if gloss == NONE_LABEL:
            return True
        e = self.get(gloss)
        if e is None or e.validation.status == "rejected":
            return False
        return e.is_validated or not self.strict

    def speech_for(self, gloss: str) -> str | None:
        """Exact speech output of a usable sign, or None (not usable / nothing to speak)."""
        if gloss == NONE_LABEL or not self.is_usable(gloss):
            return None
        e = self.get(gloss)
        return (e.speech or None) if e else None

    def usable_entries(self) -> list[VocabularyEntry]:
        return [e for e in self.entries() if self.is_usable(e.gloss)]

    def summary(self) -> dict:
        es = self.entries()
        return {
            "total": len(es),
            "validated": sum(e.validation.status == "validated" for e in es),
            "unvalidated": sum(e.validation.status == "unvalidated" for e in es),
            "rejected": sum(e.validation.status == "rejected" for e in es),
            "usable": len(self.usable_entries()),
            "strict_mode": self.strict,
        }

    # ---- mutation ------------------------------------------------------------------------
    def _write(self, data: VocabularyFile) -> None:
        text = json.dumps(data.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        replace_with_retry(tmp, self.path)
        self._data, self._mtime = None, None

    def set_validation(
        self,
        gloss: str,
        status: ValidationStatus,
        validated_by: str | None,
        reference: str | None,
        notes: str | None = None,
        motion: str | None = None,
        hands: str | None = None,
        uses_face: bool | None = None,
    ) -> VocabularyEntry:
        with self._lock:
            data = self._load().model_copy(deep=True)
            for e in data.entries:
                if e.gloss == gloss:
                    if status == "validated" and (not validated_by or not reference):
                        raise ValueError("validated_by and reference are required to validate a sign")
                    e.validation = ValidationRecord(
                        status=status,
                        validated_by=validated_by,
                        reference=reference,
                        notes=notes,
                        validated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    )
                    if motion is not None:
                        e.motion = motion  # type: ignore[assignment]
                    if hands is not None:
                        e.hands = hands  # type: ignore[assignment]
                    if uses_face is not None:
                        e.uses_face = uses_face
                    data.version += 1
                    self._write(data)
                    return e
            raise KeyError(gloss)

    def add_entry(self, entry: VocabularyEntry) -> VocabularyEntry:
        with self._lock:
            data = self._load().model_copy(deep=True)
            if any(e.gloss == entry.gloss for e in data.entries):
                raise ValueError(f"Gloss {entry.gloss} already exists")
            data.entries.append(entry)
            data.version += 1
            self._write(data)
            return entry
