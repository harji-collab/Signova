"""Automatic speech for Sign to Voice: what to say, and when, without repeating.

The recognition session asks this guard after every change to the sentence buffer. It returns
`speak` messages that the browser plays with its offline speech synthesis:

  * a recognised (or user-confirmed) sign with an exact `speech` text in the vocabulary is spoken
    once, at once:  HELLO -> "Hello", THANK_YOU -> "Thank you", NEED_WATER -> "I need water";
  * fingerspelled letters / numbers are collected into a word and the word is spoken once it is
    complete: the hands are lowered, a space is added, or a word sign follows it;
  * nothing is spoken twice: every token is spoken at most once, and the same text again within
    `repeat_ms` is not spoken unless the hands were lowered in between (on top of the engine's own
    duplicate filter);
  * typed tokens are never spoken automatically (only signed ones), and uncertain predictions are
    only spoken after the user confirms them.
"""
from __future__ import annotations

import uuid
from typing import Callable, Iterable

from ml.vocabulary import SPACE_TOKEN, char_of

from .buffer import Token

SIGNED_SOURCES = ("recognized", "confirmed", "corrected")


def spoken_word(chars: str) -> str:
    """Text to speak for a fingerspelled run: numbers as written, words in sentence case."""
    return chars if chars.isdigit() else chars[:1].upper() + chars[1:].lower()


class SpeechGuard:
    def __init__(self, speech_for: Callable[[str], str | None], repeat_ms: int = 3000, language: str = "en"):
        self.speech_for = speech_for
        self.repeat_ms = repeat_ms
        self.language = language
        self.spoken: set[str] = set()  # token ids that were spoken (or deliberately skipped)
        self.resets = 0                # word boundaries (hands lowered / reset) seen so far
        self._last: tuple[str, float, int] | None = None  # (text, time s, resets)

    # ---- events ----------------------------------------------------------------------------------
    def on_token(self, tokens: list[Token], tok: Token, now: float) -> list[dict]:
        """A token was just appended to the end of the buffer (recognised, confirmed or typed)."""
        if char_of(tok.gloss) is not None:
            return []  # letter / number: wait until the word is complete
        out = self._flush(tokens[:-1] if tokens and tokens[-1].id == tok.id else tokens, now)
        if tok.gloss == SPACE_TOKEN or tok.source not in SIGNED_SOURCES:
            self.spoken.add(tok.id)
            return out
        text = self.speech_for(tok.gloss)
        if text:
            out += self._say(text, tok.gloss, [tok.id], now)
        return out

    def on_boundary(self, tokens: list[Token], now: float) -> list[dict]:
        """Hands lowered (or the session was reset): the current word is complete."""
        self.resets += 1
        return self._flush(tokens, now)

    def forget(self, token_ids: Iterable[str]) -> None:
        self.spoken.difference_update(token_ids)

    # ---- internals -------------------------------------------------------------------------------
    def _flush(self, tokens: list[Token], now: float) -> list[dict]:
        """Speak the fingerspelled word at the end of `tokens`, if it was signed and not yet spoken."""
        run: list[Token] = []
        for t in reversed(tokens):
            if char_of(t.gloss) is None or t.id in self.spoken:
                break
            run.append(t)
        run.reverse()
        if not run:
            return []
        ids = [t.id for t in run]
        if not any(t.source in SIGNED_SOURCES for t in run):
            self.spoken.update(ids)
            return []
        word = "".join(char_of(t.gloss) or "" for t in run)
        return self._say(spoken_word(word), None, ids, now)

    def _say(self, text: str, gloss: str | None, token_ids: list[str], now: float) -> list[dict]:
        self.spoken.update(token_ids)
        last = self._last
        if last and last[0] == text and last[2] == self.resets and (now - last[1]) * 1000 < self.repeat_ms:
            return []  # same words again too soon, hands never lowered: do not repeat
        self._last = (text, now, self.resets)
        return [{
            "type": "speak",
            "utterance_id": uuid.uuid4().hex[:12],
            "text": text,
            "gloss": gloss,
            "token_ids": token_ids,
            "language": self.language,
        }]
