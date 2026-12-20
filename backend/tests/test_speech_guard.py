"""Automatic speech in Sign to Voice: spoken once, never repeated, only for signed tokens.

The classifiers here are FakeClassifier stand-ins (fixed probabilities) driven by synthetic
landmark frames; they test the session / speech logic, not recognition accuracy.
"""
from backend.app.services.recognition.buffer import SentenceBuffer
from backend.app.services.recognition.engine import EngineConfig, RecognitionEngine
from backend.app.services.recognition.session import RecognitionSession
from backend.app.services.recognition.speech import SpeechGuard, spoken_word

from .conftest import FakeClassifier
from .synth import dynamic_frames, empty_frames, static_frames

SPEECH = {"HELLO": "Hello", "THANK_YOU": "Thank you", "NEED_WATER": "I need water"}


def make_session(static=None, dynamic=None, auto_speak=True, **cfg):
    eng = RecognitionEngine(EngineConfig(**cfg), static, dynamic, lambda g: True)
    return RecognitionSession(eng, "local", lambda g: True, {}, speech_for=SPEECH.get, auto_speak=auto_speak)


def feed(sess, frames):
    out = []
    for f in frames:
        out.extend(sess.on_frame(f))
    return out


def spoken(msgs):
    return [m["text"] for m in msgs if m["type"] == "speak"]


def test_word_sign_is_spoken_once_with_its_exact_text():
    sess = make_session(static=FakeClassifier("static", ["HELLO", "YES"], [0.95, 0.05]))
    msgs = feed(sess, static_frames("A", 40))
    assert spoken(msgs) == ["Hello"]
    speak = next(m for m in msgs if m["type"] == "speak")
    assert speak["gloss"] == "HELLO" and speak["language"] == "en" and len(speak["token_ids"]) == 1
    assert sess.buffer.glosses() == ["HELLO"]


def test_nothing_is_spoken_unless_auto_speak_is_on_and_old_tokens_are_not_replayed():
    sess = make_session(static=FakeClassifier("static", ["HELLO", "YES"], [0.95, 0.05]), auto_speak=False)
    assert spoken(feed(sess, static_frames("A", 40))) == []
    out = sess.on_control({"type": "configure", "auto_speak": True})
    assert out[0]["auto_speak"] is True
    # lowering the hands completes nothing new: HELLO was already handled while muted
    assert spoken(feed(sess, empty_frames(6, t0=2000))) == []
    bad = sess.on_control({"type": "configure", "auto_speak": "yes"})
    assert bad[0]["type"] == "error"


def test_fingerspelled_word_is_spoken_when_the_hands_are_lowered():
    calls = {"n": 0}

    def letters(x):
        calls["n"] += 1
        return [0.95, 0.05] if calls["n"] == 1 else [0.05, 0.95]

    sess = make_session(static=FakeClassifier("static", ["FS_H", "FS_I"], fn=letters))
    msgs = feed(sess, static_frames("A", 20) + dynamic_frames("wave", 12, t0=700) + static_frames("B", 20, t0=1100))
    assert sess.buffer.glosses() == ["FS_H", "FS_I"]
    assert spoken(msgs) == []  # the word is not finished yet
    msgs = feed(sess, empty_frames(6, t0=2000))
    assert spoken(msgs) == ["Hi"]
    # the finished word also gets an automatic word break, so the text matches what was spoken
    assert sess.buffer.glosses() == ["FS_H", "FS_I", "_SPACE"]
    assert sess.buffer.tokens[-1].source == "auto"
    assert spoken(feed(sess, empty_frames(6, t0=2300))) == []  # never twice
    assert sess.buffer.glosses() == ["FS_H", "FS_I", "_SPACE"]  # and no second break


def test_space_completes_a_spelled_word_and_typed_tokens_are_not_spoken():
    sess = make_session(static=FakeClassifier("static", ["NUM_2", "YES"], [0.95, 0.05]))
    feed(sess, static_frames("A", 20))
    out = sess.on_control({"type": "buffer", "op": "space"})
    assert spoken(out) == ["2"]
    out = sess.on_control({"type": "buffer", "op": "append", "gloss": "HELLO"})
    assert spoken(out) == []  # typed by the user, not signed


def test_same_sign_again_without_lowering_hands_is_not_spoken_twice():
    # duplicate_window_ms=0 disables the engine's own duplicate filter, so only the guard acts here
    sess = make_session(static=FakeClassifier("static", ["HELLO", "YES"], [0.95, 0.05]), duplicate_window_ms=0)
    frames = static_frames("A", 20) + dynamic_frames("wave", 12, t0=700) + static_frames("A", 20, t0=1100)
    msgs = feed(sess, frames)
    assert sess.buffer.glosses() == ["HELLO", "HELLO"]
    assert spoken(msgs) == ["Hello"]
    # after the hands are lowered the same sign may be spoken again
    msgs = feed(sess, empty_frames(6, t0=2000) + static_frames("A", 20, t0=2300))
    assert spoken(msgs) == ["Hello"]


def test_uncertain_sign_is_spoken_only_after_confirmation():
    sess = make_session(static=FakeClassifier("static", ["THANK_YOU", "YES"], [0.7, 0.3]))
    msgs = feed(sess, static_frames("A", 20))
    assert spoken(msgs) == []
    cand = next(m["candidate"] for m in msgs if m.get("candidate"))
    out = sess.on_control({"type": "confirm", "candidate_id": cand["id"]})
    assert spoken(out) == ["Thank you"]


def test_guard_speaks_pending_word_before_a_following_sign():
    guard = SpeechGuard(SPEECH.get)
    buf = SentenceBuffer()
    msgs = []
    for g in ("FS_A", "FS_N", "FS_U", "NEED_WATER"):
        tok = buf.append(g, "recognized", 0.9)
        msgs += guard.on_token(buf.tokens, tok, now=10.0)
    assert [m["text"] for m in msgs] == ["Anu", "I need water"]
    assert guard.on_boundary(buf.tokens, now=11.0) == []
    assert spoken_word("25") == "25" and spoken_word("HI") == "Hi"
