"""Editable sentence buffer of confirmed sign tokens (per recognition session)."""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass
from typing import Optional

from ml.vocabulary import SPACE_TOKEN, char_of, preview_text

MAX_TOKENS = 64
MAX_HISTORY = 50


@dataclass
class Token:
    id: str
    gloss: str
    source: str  # recognized | confirmed | corrected | typed | auto (word break after lowered hands)
    confidence: Optional[float]
    created_at: float


class SentenceBuffer:
    def __init__(self):
        self.tokens: list[Token] = []
        self._history: list[list[Token]] = []

    def _checkpoint(self) -> None:
        self._history.append([Token(**asdict(t)) for t in self.tokens])
        if len(self._history) > MAX_HISTORY:
            self._history.pop(0)

    def space(self) -> Token | None:
        """Word break between fingerspelled letters/numbers (ignored if the buffer already ends in one)."""
        if not self.tokens or self.tokens[-1].gloss == SPACE_TOKEN:
            return None
        return self.append(SPACE_TOKEN, "typed")

    def append(self, gloss: str, source: str, confidence: float | None = None) -> Token:
        if len(self.tokens) >= MAX_TOKENS:
            raise ValueError(f"sentence buffer is full ({MAX_TOKENS} tokens)")
        self._checkpoint()
        tok = Token(uuid.uuid4().hex[:12], gloss, source, confidence, time.time())
        self.tokens.append(tok)
        return tok

    def insert(self, index: int, gloss: str, source: str = "typed") -> Token:
        if len(self.tokens) >= MAX_TOKENS:
            raise ValueError(f"sentence buffer is full ({MAX_TOKENS} tokens)")
        self._checkpoint()
        tok = Token(uuid.uuid4().hex[:12], gloss, source, None, time.time())
        self.tokens.insert(max(0, min(index, len(self.tokens))), tok)
        return tok

    def _find(self, token_id: str) -> int:
        for i, t in enumerate(self.tokens):
            if t.id == token_id:
                return i
        raise KeyError(token_id)

    def replace(self, token_id: str, gloss: str) -> Token:
        i = self._find(token_id)
        self._checkpoint()
        old = self.tokens[i]
        self.tokens[i] = Token(old.id, gloss, "corrected", None, time.time())
        return self.tokens[i]

    def delete(self, token_id: str) -> None:
        i = self._find(token_id)
        self._checkpoint()
        self.tokens.pop(i)

    def undo(self) -> bool:
        if not self._history:
            return False
        self.tokens = self._history.pop()
        return True

    def clear(self) -> None:
        if self.tokens:
            self._checkpoint()
        self.tokens = []

    def glosses(self) -> list[str]:
        return [t.gloss for t in self.tokens]

    def snapshot(self) -> dict:
        def kind(g: str) -> str:
            if g == SPACE_TOKEN:
                return "space"
            c = char_of(g)
            return "sign" if c is None else ("digit" if c.isdigit() else "letter")

        return {
            "tokens": [asdict(t) | {"kind": kind(t.gloss), "display": char_of(t.gloss) or ("␣" if t.gloss == SPACE_TOKEN
                                                                                            else t.gloss)}
                       for t in self.tokens],
            # fingerspelled letters / numbers are joined into words; SPACE tokens separate words
            "text_preview": preview_text(self.glosses()),
            "can_undo": bool(self._history),
        }
