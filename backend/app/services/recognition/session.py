"""Recognition sessions: one per WebSocket connection, bounded and thread-safe."""
from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Awaitable, Callable

from ml.preprocessing.landmarks import LandmarkFrame, LandmarkValidationError
from ml.vocabulary import SPACE_TOKEN, char_of

from .buffer import SentenceBuffer
from .engine import Decision, RecognitionEngine
from .speech import SIGNED_SOURCES, SpeechGuard

MAX_PENDING_CANDIDATES = 5
MODEL_UNAVAILABLE_NOTICE_MS = 5000


class RecognitionSession:
    def __init__(
        self,
        engine: RecognitionEngine,
        user_id: str,
        is_usable: Callable[[str], bool],
        model_info: dict[str, Any],
        status_interval_ms: int = 250,
        speech_for: Callable[[str], str | None] | None = None,
        auto_speak: bool = False,
        speech_repeat_ms: int = 3000,
    ):
        self.id = uuid.uuid4().hex[:16]
        self.user_id = user_id
        self.engine = engine
        self.is_usable = is_usable
        self.model_info = model_info
        self.buffer = SentenceBuffer()
        self.candidates: OrderedDict[str, dict] = OrderedDict()
        self.status_interval_ms = status_interval_ms
        self.lock = threading.Lock()
        self.frames_received = 0
        self.frames_dropped = 0
        self.frames_invalid = 0
        self.started_at = time.time()
        self._fps = 0.0
        self._last_frame_wall: float | None = None
        self._last_status_wall = 0.0
        self._last_state: str | None = None
        self._last_unavailable: dict[str, float] = {}
        # automatic speech (see speech.py). The guard always tracks what was said, so switching
        # auto_speak on later never replays old tokens; messages are only sent while it is on.
        self.speech = SpeechGuard(speech_for or (lambda g: None), speech_repeat_ms)
        self.auto_speak = auto_speak
        self._hand_resets_seen = engine.hand_resets

    # ---- frames ------------------------------------------------------------------------------
    def on_frame(self, raw: dict) -> list[dict]:
        with self.lock:
            now = time.time()
            if self._last_frame_wall is not None:
                dt = max(now - self._last_frame_wall, 1e-3)
                self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt) if self._fps else 1.0 / dt
            self._last_frame_wall = now
            try:
                frame = LandmarkFrame.from_dict(raw)
            except LandmarkValidationError as exc:
                self.frames_invalid += 1
                return [{"type": "error", "code": "INVALID_FRAME", "message": str(exc)}]
            self.frames_received += 1
            msgs: list[dict] = []
            for d in self.engine.process(frame):
                msgs.extend(self._on_decision(d, now))
            if self.engine.hand_resets != self._hand_resets_seen:  # hands lowered: the word is complete
                self._hand_resets_seen = self.engine.hand_resets
                msgs.extend(self._word_boundary(now))
            state_changed = self.engine.state != self._last_state
            if state_changed or (now - self._last_status_wall) * 1000 >= self.status_interval_ms:
                msgs.append(self.status_message(frame))
                self._last_status_wall = now
                self._last_state = self.engine.state
            return msgs

    def status_message(self, frame: LandmarkFrame | None = None) -> dict:
        hands = []
        if frame is not None:
            if frame.left_hand is not None:
                hands.append("left")
            if frame.right_hand is not None:
                hands.append("right")
        return {
            "type": "status",
            "status": {
                "state": self.engine.state,
                "hands": hands,
                "fps": round(self._fps, 1),
                "frames_received": self.frames_received,
                "frames_dropped": self.frames_dropped,
                "inference_count": self.engine.inference_count,
                "models": self.model_info,
            },
        }

    def _on_decision(self, d: Decision, now: float) -> list[dict]:
        pred = d.to_dict()
        if d.status == "model_unavailable":
            kind = d.model_kind or "unknown"
            last = self._last_unavailable.get(kind, 0.0)
            if (now - last) * 1000 < MODEL_UNAVAILABLE_NOTICE_MS:
                return []
            self._last_unavailable[kind] = now
            return [{"type": "prediction", "prediction": pred}]
        if d.status == "accepted" and d.gloss:
            tok = self.buffer.append(d.gloss, "recognized", d.confidence)
            return [
                {"type": "prediction", "prediction": pred, "token_id": tok.id},
                {"type": "buffer", "buffer": self.buffer.snapshot()},
                *self._speak(self.speech.on_token(self.buffer.tokens, tok, now)),
            ]
        if d.status == "uncertain" and d.gloss:
            cid = uuid.uuid4().hex[:12]
            cand = {
                "id": cid,
                "status": "uncertain",
                "gloss": d.gloss,
                "confidence": round(d.confidence or 0.0, 4),
                "alternatives": d.alternatives,
                "model_kind": d.model_kind,
                "created_at": now,
            }
            self.candidates[cid] = cand
            while len(self.candidates) > MAX_PENDING_CANDIDATES:
                self.candidates.popitem(last=False)
            return [{"type": "prediction", "prediction": pred, "candidate": cand}]
        return [{"type": "prediction", "prediction": pred}]

    # ---- control messages --------------------------------------------------------------------
    def on_control(self, msg: dict) -> list[dict]:
        with self.lock:
            t = msg.get("type")
            try:
                if t == "confirm":
                    return self._confirm(msg)
                if t == "dismiss":
                    self.candidates.pop(str(msg.get("candidate_id")), None)
                    return [{"type": "candidates", "candidates": list(self.candidates.values())}]
                if t == "buffer":
                    return self._buffer_op(msg)
                if t == "reset":
                    self.engine.reset()
                    return [self.status_message(), *self._word_boundary(time.time())]
                if t == "configure":
                    return self._configure(msg)
                if t == "ping":
                    return [{"type": "pong", "t": msg.get("t")}]
                if t == "get_state":
                    return [self.state_message()]
            except KeyError as exc:
                return [{"type": "error", "code": "NOT_FOUND", "message": f"unknown id {exc}"}]
            except ValueError as exc:
                return [{"type": "error", "code": "INVALID_REQUEST", "message": str(exc)}]
            return [{"type": "error", "code": "UNKNOWN_MESSAGE", "message": f"unknown message type {t!r}"}]

    def _configure(self, msg: dict) -> list[dict]:
        if "camera_aspect" in msg:
            a = float(msg["camera_aspect"])
            if not 0.2 < a < 5.0:
                raise ValueError("camera_aspect must be width/height between 0.2 and 5")
            self.engine.camera_aspect = a
        if "auto_speak" in msg:
            if not isinstance(msg["auto_speak"], bool):
                raise ValueError("auto_speak must be true or false")
            self.auto_speak = msg["auto_speak"]
        return [{"type": "configured", "camera_aspect": round(self.engine.camera_aspect, 4),
                 "auto_speak": self.auto_speak}]

    def _speak(self, msgs: list[dict]) -> list[dict]:
        return msgs if self.auto_speak else []

    def _word_boundary(self, now: float) -> list[dict]:
        """Hands lowered / reset: a signed fingerspelled word is complete. It is spoken (if auto-speech
        is on) and followed by an automatic word break, so the text shows the same words that were
        spoken ("HI 25", not "HI25"). The break is an ordinary token: Undo removes it."""
        out = self._speak(self.speech.on_boundary(self.buffer.tokens, now))
        toks = self.buffer.tokens
        if toks and char_of(toks[-1].gloss) is not None and toks[-1].source in SIGNED_SOURCES:
            try:
                tok = self.buffer.append(SPACE_TOKEN, "auto")
            except ValueError:  # buffer full
                return out
            self.speech.spoken.add(tok.id)
            out.insert(0, {"type": "buffer", "buffer": self.buffer.snapshot()})
        return out

    def _confirm(self, msg: dict) -> list[dict]:
        cid = str(msg.get("candidate_id"))
        cand = self.candidates.get(cid)
        if cand is None:
            raise KeyError(cid)
        gloss = str(msg.get("gloss") or cand["gloss"])
        if not self.is_usable(gloss):
            raise ValueError(f"{gloss} is not a validated vocabulary sign")
        source = "confirmed" if gloss == cand["gloss"] else "corrected"
        tok = self.buffer.append(gloss, source, cand["confidence"] if source == "confirmed" else None)
        self.candidates.pop(cid, None)
        out = [
            {"type": "buffer", "buffer": self.buffer.snapshot()},
            {"type": "candidates", "candidates": list(self.candidates.values())},
            *self._speak(self.speech.on_token(self.buffer.tokens, tok, time.time())),
        ]
        if source == "corrected":
            out.append({
                "type": "correction_recorded_locally",
                "predicted": cand["gloss"],
                "corrected": gloss,
                "token_id": tok.id,
                "hint": "POST /api/feedback with consent to add this correction to the review queue",
            })
        return out

    def _buffer_op(self, msg: dict) -> list[dict]:
        op = msg.get("op")
        spoken: list[dict] = []
        if op == "undo":
            self.buffer.undo()
        elif op == "clear":
            self.buffer.clear()
        elif op == "space":  # word break: also completes (and speaks) a fingerspelled word
            tok = self.buffer.space()
            if tok is not None:
                spoken = self.speech.on_token(self.buffer.tokens, tok, time.time())
        elif op == "delete":
            self.buffer.delete(str(msg.get("token_id")))
        elif op in ("replace", "insert", "append"):
            gloss = str(msg.get("gloss", ""))
            if not self.is_usable(gloss):
                raise ValueError(f"{gloss!r} is not a validated vocabulary sign")
            if op == "replace":
                self.buffer.replace(str(msg.get("token_id")), gloss)
            elif op == "insert":
                self.buffer.insert(int(msg.get("index", len(self.buffer.tokens))), gloss)
            else:  # typed signs are not spoken automatically, but they do end a spelled word
                tok = self.buffer.append(gloss, "typed")
                spoken = self.speech.on_token(self.buffer.tokens, tok, time.time())
        else:
            raise ValueError(f"unknown buffer op {op!r}")
        return [{"type": "buffer", "buffer": self.buffer.snapshot()}, *self._speak(spoken)]

    def state_message(self) -> dict:
        return {
            "type": "session",
            "session_id": self.id,
            "user_id": self.user_id,
            "models": self.model_info,
            "buffer": self.buffer.snapshot(),
            "candidates": list(self.candidates.values()),
            "auto_speak": self.auto_speak,
        }


Closer = Callable[[int, str], Awaitable[None]]


class SessionManager:
    """Enforces the maximum number of concurrent recognition sessions.

    A new session supersedes the oldest one (closing its socket with code 4001) so a
    reloaded browser tab never leaves the user locked out by a stale connection.
    """

    def __init__(self, max_sessions: int = 1):
        self.max_sessions = max(1, max_sessions)
        self._sessions: OrderedDict[str, Closer] = OrderedDict()
        self._lock = asyncio.Lock()

    @property
    def active_count(self) -> int:
        return len(self._sessions)

    async def register(self, session_id: str, closer: Closer) -> None:
        async with self._lock:
            while len(self._sessions) >= self.max_sessions:
                old_id, old_closer = self._sessions.popitem(last=False)
                try:
                    await old_closer(4001, "superseded by a newer recognition session")
                except Exception:  # pragma: no cover - socket already gone
                    pass
            self._sessions[session_id] = closer

    async def unregister(self, session_id: str) -> None:
        async with self._lock:
            self._sessions.pop(session_id, None)
