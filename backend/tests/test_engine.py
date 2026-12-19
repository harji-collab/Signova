import numpy as np

from backend.app.services.recognition.buffer import SentenceBuffer
from backend.app.services.recognition.engine import EngineConfig, RecognitionEngine, decide, predict_once
from backend.app.services.recognition.session import RecognitionSession
from ml.preprocessing.landmarks import LandmarkFrame, LandmarkSequence

from .conftest import FakeClassifier
from .synth import dynamic_frames, empty_frames, static_frames

ALLOW_ALL = lambda g: True  # noqa: E731


def run(engine, frames):
    out = []
    for f in frames:
        out.extend(engine.process(LandmarkFrame.from_dict(f)))
    return out


def make_engine(static=None, dynamic=None, allowed=ALLOW_ALL, **cfg):
    return RecognitionEngine(EngineConfig(**cfg), static, dynamic, allowed)


def test_no_hands_never_predicts():
    clf = FakeClassifier("static", ["HELLO", "YES"], [0.99, 0.01])
    eng = make_engine(static=clf)
    assert run(eng, empty_frames(60)) == []
    assert clf.calls == 0
    assert eng.state == "no_hands"


def test_static_hold_accepted_once_per_hold():
    clf = FakeClassifier("static", ["HELLO", "YES"], [0.95, 0.05])
    eng = make_engine(static=clf)
    out = run(eng, static_frames("A", 40))
    accepted = [d for d in out if d.status == "accepted"]
    assert len(accepted) == 1 and accepted[0].gloss == "HELLO"


def test_low_confidence_is_unknown_and_mid_is_uncertain():
    eng = make_engine(static=FakeClassifier("static", ["HELLO", "YES", "NO"], [0.4, 0.35, 0.25]))
    out = run(eng, static_frames("A", 20))
    assert [d.status for d in out] == ["unknown"]
    assert out[0].gloss is None
    eng = make_engine(static=FakeClassifier("static", ["HELLO", "YES"], [0.7, 0.3]))
    out = run(eng, static_frames("A", 20))
    assert out[0].status == "uncertain" and out[0].gloss == "HELLO"
    assert out[0].alternatives[0]["gloss"] == "HELLO"


def test_none_class_and_disallowed_labels_are_rejected():
    eng = make_engine(static=FakeClassifier("static", ["_NONE", "HELLO"], [0.9, 0.1]))
    out = run(eng, static_frames("A", 20))
    assert out[0].status == "unknown"
    # HELLO is not allowed (e.g. validation revoked) -> its probability mass is removed
    eng = make_engine(static=FakeClassifier("static", ["HELLO", "YES"], [0.9, 0.1]), allowed=lambda g: g != "HELLO")
    out = run(eng, static_frames("A", 20))
    assert all(d.gloss != "HELLO" for d in out)


def test_duplicate_suppressed_until_hands_reset():
    clf = FakeClassifier("static", ["HELLO", "YES"], [0.95, 0.05])
    eng = make_engine(static=clf, duplicate_window_ms=10_000)
    frames = static_frames("A", 20) + dynamic_frames("wave", 10, t0=700) + static_frames("A", 20, t0=1100)
    out = [d for d in run(eng, frames) if d.status == "accepted"]
    assert len(out) == 1  # same sign re-held without lowering hands -> suppressed
    frames2 = empty_frames(6, t0=2000) + static_frames("A", 20, t0=2300)
    out2 = [d for d in run(eng, frames2) if d.status == "accepted"]
    assert len(out2) == 1  # after lowering hands, the same sign may be signed again


def test_dynamic_segment_classified_when_motion_ends():
    dyn = FakeClassifier("dynamic", ["THANK_YOU", "HELP"], [0.92, 0.08])
    eng = make_engine(dynamic=dyn)
    frames = dynamic_frames("wave", 30) + static_frames("B", 14, t0=1000, cx=0.4, cy=0.35)
    out = run(eng, frames)
    accepted = [d for d in out if d.status == "accepted"]
    assert len(accepted) == 1 and accepted[0].gloss == "THANK_YOU" and accepted[0].model_kind == "dynamic"


def test_dynamic_segment_classified_when_hands_lowered():
    dyn = FakeClassifier("dynamic", ["THANK_YOU", "HELP"], [0.1, 0.9])
    eng = make_engine(dynamic=dyn)
    out = run(eng, dynamic_frames("circle", 30) + empty_frames(6, t0=1000))
    accepted = [d for d in out if d.status == "accepted"]
    assert len(accepted) == 1 and accepted[0].gloss == "HELP"
    assert eng.state == "no_hands"


def test_missing_model_reports_unavailable():
    eng = make_engine()
    out = run(eng, static_frames("A", 20))
    assert out and out[0].status == "model_unavailable"


def test_predict_once_auto_kind():
    s = FakeClassifier("static", ["HELLO", "YES"], [0.95, 0.05])
    d = FakeClassifier("dynamic", ["THANK_YOU", "HELP"], [0.1, 0.9])
    cfg = EngineConfig()
    assert predict_once(LandmarkSequence.from_dicts(static_frames("A", 10)), "auto", s, d, cfg, ALLOW_ALL).gloss == "HELLO"
    assert predict_once(LandmarkSequence.from_dicts(dynamic_frames("wave", 30)), "auto", s, d, cfg, ALLOW_ALL).gloss == "HELP"
    assert predict_once(LandmarkSequence.from_dicts(empty_frames(5)), "auto", s, d, cfg, ALLOW_ALL).status == "no_hands"


def test_threshold_offset_personalization():
    clf = FakeClassifier("static", ["HELLO", "YES"], [0.8, 0.2])
    cfg = EngineConfig()
    assert decide(np.array([0.8, 0.2]), clf, cfg, ALLOW_ALL).status == "uncertain"
    assert decide(np.array([0.8, 0.2]), clf, cfg, ALLOW_ALL, threshold_offset=-0.1).status == "accepted"


def test_sentence_buffer_ops():
    b = SentenceBuffer()
    t1 = b.append("HELLO", "recognized", 0.9)
    b.append("YOU", "recognized", 0.9)
    b.replace(t1.id, "HELP")
    assert b.glosses() == ["HELP", "YOU"]
    b.undo()
    assert b.glosses() == ["HELLO", "YOU"]
    b.clear()
    assert b.glosses() == []
    b.undo()
    assert b.glosses() == ["HELLO", "YOU"]


def test_session_uncertain_candidate_confirm_and_correct():
    clf = FakeClassifier("static", ["HELLO", "YES"], [0.7, 0.3])
    eng = make_engine(static=clf)
    sess = RecognitionSession(eng, "local", lambda g: g in ("HELLO", "YES"), {})
    msgs = []
    for f in static_frames("A", 20):
        msgs.extend(sess.on_frame(f))
    cands = [m["candidate"] for m in msgs if m.get("candidate")]
    assert len(cands) == 1
    out = sess.on_control({"type": "confirm", "candidate_id": cands[0]["id"], "gloss": "YES"})
    assert any(m["type"] == "correction_recorded_locally" for m in out)
    assert sess.buffer.glosses() == ["YES"]
    bad = sess.on_control({"type": "buffer", "op": "append", "gloss": "WATER"})
    assert bad[0]["type"] == "error"  # not a usable sign
    assert sess.on_control({"type": "nope"})[0]["code"] == "UNKNOWN_MESSAGE"
