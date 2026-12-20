"""Alphabet / number recognition: hands-only features, safety rules, spelling buffer, split, registry.

Synthetic geometry here is TEST-ONLY (backend/tests/synth.py). Tests that use the real trained
model / landmark cache are skipped automatically when those local, git-ignored artifacts are absent.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from backend.app.core.config import REPO_ROOT
from backend.app.services.recognition.buffer import SentenceBuffer
from backend.app.services.recognition.engine import Decision, EngineConfig, RecognitionEngine, guard_static
from ml.datasets.isl_images.groups import make_split, source_and_frame
from ml.models.ood import MahalanobisGate
from ml.models.registry import ModelRegistry, RegistryError
from ml.preprocessing.features import FeatureConfig, frame_features
from ml.preprocessing.landmarks import LandmarkFrame, LandmarkSequence
from ml.vocabulary import SPACE_TOKEN, char_of, compose, preview_text

from .conftest import FakeClassifier
from .synth import SHAPES, empty_frames, hand, pose

HANDS = FeatureConfig(use_pose=False, use_face=False, reference="hands")


def two_hand_seq(rng, n=1, aspect=1.0):
    s = LandmarkSequence.empty(n)
    for i in range(n):
        s.right_hand[i] = np.asarray(hand(0.35, 0.5, SHAPES["A"], size=0.1, rng=rng))
        s.left_hand[i] = np.asarray(hand(0.6, 0.45, SHAPES["B"], size=0.09, rot_deg=30, rng=rng))
    s.present[:, :2] = True
    s.meta["aspect"] = aspect
    return s


# ---- hands-only features -------------------------------------------------------------------------
def test_hands_features_keep_inter_hand_relation_and_invariances():
    rng = np.random.default_rng(0)
    s = two_hand_seq(rng)
    f = frame_features(s, HANDS)
    assert f.shape == (1, HANDS.frame_dim) == (1, 159)
    # translation + uniform scale of the whole scene -> identical features
    t = s.slice(0, 1)
    for h in (t.left_hand, t.right_hand):
        h[..., :2] = h[..., :2] * 0.6 + 0.15
        h[..., 2] *= 0.6
    assert np.allclose(frame_features(t, HANDS), f, atol=1e-4)
    # moving ONE hand relative to the other changes the inter-hand / contact features
    u = s.slice(0, 1)
    u.left_hand[..., 0] += 0.1
    g = frame_features(u, HANDS)
    assert not np.allclose(g[:, 136:], f[:, 136:])
    # aspect correction: same physical geometry captured at 16:9 -> same features
    a = 16 / 9
    w = s.slice(0, 1)
    for h in (w.left_hand, w.right_hand):
        h[..., 0] /= a
        h[..., 2] /= a
    w.meta["aspect"] = a
    assert np.allclose(frame_features(w, HANDS), f, atol=1e-4)


def test_hands_features_do_not_depend_on_handedness_labels_or_pose():
    rng = np.random.default_rng(1)
    s = two_hand_seq(rng)
    swapped = s.slice(0, 1)
    swapped.left_hand, swapped.right_hand = s.right_hand.copy(), s.left_hand.copy()  # mislabelled hands
    assert np.allclose(frame_features(swapped, HANDS), frame_features(s, HANDS))
    with_pose = s.slice(0, 1)
    with_pose.pose[0] = np.asarray(pose())
    with_pose.present[0, 2] = True
    assert np.allclose(frame_features(with_pose, HANDS), frame_features(s, HANDS))
    one = s.slice(0, 1)
    one.present[0, 0] = False
    one.left_hand[:] = 0
    f1 = frame_features(one, HANDS)
    assert f1[0, 0] == 1 and f1[0, 68] == 0 and np.all(f1[0, 136:] == 0)  # missing-hand mask


def test_body_reference_fingerprint_unchanged():
    assert "reference" not in FeatureConfig().to_dict()
    assert FeatureConfig.from_dict(HANDS.to_dict()) == HANDS


# ---- leakage-safe split --------------------------------------------------------------------------
def test_block_split_has_no_mixed_blocks_and_guards_boundaries():
    rel = np.array([f"{c}/{i}.jpg" for c in "AB" for i in range(600)] + ["A/001.jpg", "B/100 copy.jpg"])
    label = np.array([0] * 600 + [1] * 600 + [0, 1])
    split, group = make_split(rel, label, block=100, guard=5, seed=1)
    assert source_and_frame("A/100 copy.jpg")[0] == "secondary" and split[-1] == split[-2] == "external"
    for gid in np.unique(group[group >= 0]):
        kinds = set(split[group == gid]) - {"guard"}
        assert len(kinds) == 1, kinds
    assert (split == "guard").sum() > 0 and {"train", "val", "test"} <= set(split)


# ---- unknown-sign gate ---------------------------------------------------------------------------
def test_mahalanobis_gate_rejects_far_inputs():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 1, (300, 8)), rng.normal(5, 1, (300, 8))]).astype(np.float32)
    y = np.array([0] * 300 + [1] * 300)
    gate = MahalanobisGate.fit(X, y, X[::3], quantile=0.95)
    assert gate.is_known(X).mean() > 0.9
    assert not gate.is_known(np.full((1, 8), 40.0, np.float32))[0]


# ---- static safety rules -------------------------------------------------------------------------
class GatedFake(FakeClassifier):
    def __init__(self, labels, probs, gate=None, hands_required=None):
        super().__init__("static", labels, probs)
        self.feature_config = HANDS
        self.ood = gate
        self.hands_required = hands_required or {}


def _frames(n, two=False, t0=0.0):
    rng = np.random.default_rng(3)
    return [{"t": t0 + i * 33.3, "right_hand": hand(0.4, 0.4, SHAPES["A"], rng=rng),
             "left_hand": hand(0.55, 0.4, SHAPES["B"], rng=rng) if two else None, "pose": None, "face": None}
            for i in range(n)]


def _run(engine, frames):
    out = []
    for f in frames:
        out.extend(engine.process(LandmarkFrame.from_dict(f)))
    return out


def test_two_handed_sign_seen_with_one_hand_is_rejected():
    clf = GatedFake(["FS_A", "FS_B"], [0.97, 0.03], hands_required={"FS_A": 2, "FS_B": 1})
    eng = RecognitionEngine(EngineConfig(), clf, None, lambda g: True, camera_aspect=4 / 3)
    out = _run(eng, _frames(30, two=False))
    assert out and all(d.status == "unknown" for d in out) and "two-handed" in out[0].reason
    eng2 = RecognitionEngine(EngineConfig(), clf, None, lambda g: True)
    out2 = _run(eng2, _frames(30, two=True))
    assert [d.gloss for d in out2 if d.status == "accepted"] == ["FS_A"]


def test_ood_gate_blocks_confident_prediction():
    far = MahalanobisGate(np.zeros(159), np.ones(159), np.full((2, 159), 50.0), np.eye(159), threshold=1.0,
                          quantile=0.95)
    clf = GatedFake(["FS_A", "FS_B"], [0.99, 0.01], gate=far)
    eng = RecognitionEngine(EngineConfig(), clf, None, lambda g: True)
    out = _run(eng, _frames(30, two=True))
    assert out and all(d.status == "unknown" and d.gloss is None for d in out)
    assert "unlike any trained sign" in out[0].reason


def test_unstable_hold_is_downgraded_to_uncertain():
    flip = iter([[0.95, 0.05], [0.05, 0.95], [0.05, 0.95], [0.95, 0.05]] * 10)
    clf = GatedFake(["FS_A", "FS_B"], None)
    clf._fn = lambda x: next(flip)
    seq = LandmarkSequence.from_frames([LandmarkFrame.from_dict(f) for f in _frames(4, two=True)])
    d = Decision("accepted", gloss="FS_A", confidence=0.5, margin=0.0, model_kind="static")
    probs = [np.array(p) for p in ([0.95, 0.05], [0.05, 0.95], [0.05, 0.95])]
    out = guard_static(d, clf, probs, [], seq, EngineConfig(min_agreement=0.6))
    assert out.status == "uncertain" and "unstable" in out.reason


def test_confirmation_duration_in_ms():
    clf = GatedFake(["FS_A", "FS_B"], [0.97, 0.03])
    fast = RecognitionEngine(EngineConfig(static_hold_frames=4, static_hold_ms=0), clf, None, lambda g: True)
    slow = RecognitionEngine(EngineConfig(static_hold_frames=4, static_hold_ms=900), clf, None, lambda g: True)
    frames = _frames(20, two=True)  # ~0.63 s of holding
    assert any(d.status == "accepted" for d in _run(fast, frames))
    assert _run(slow, frames) == []
    assert any(d.status == "accepted" for d in _run(slow, _frames(40, two=True, t0=10_000)))


def test_no_hands_and_resting_never_emit():
    clf = GatedFake(["FS_A", "FS_B"], [0.99, 0.01])
    eng = RecognitionEngine(EngineConfig(), clf, None, lambda g: True, rest_zone_y=0.8)
    assert _run(eng, empty_frames(50)) == []
    rest = [{"t": i * 33.3, "right_hand": hand(0.4, 0.9, SHAPES["A"]), "left_hand": None, "pose": None,
             "face": None} for i in range(50)]
    assert _run(eng, rest) == [] and clf.calls == 0


# ---- spelling buffer + rendering ---------------------------------------------------------------------
def test_compose_spelled_words_and_word_signs():
    assert char_of("FS_A") == "A" and char_of("NUM_7") == "7" and char_of("I") is None and char_of("HELLO") is None
    g = ["FS_H", "FS_I", SPACE_TOKEN, "NUM_2", "NUM_5", "THANK_YOU", "FS_O", "FS_K"]
    assert compose(g) == [("SPELLED_HI", "HI"), ("SPELLED_25", "25"), ("THANK_YOU", None), ("SPELLED_OK", "OK")]
    assert preview_text(g) == "HI 25 THANK_YOU OK"


def test_buffer_space_undo_clear():
    b = SentenceBuffer()
    for g in ("FS_H", "FS_I"):
        b.append(g, "recognized", 0.9)
    assert b.space() is not None and b.space() is None  # no double spaces
    b.append("NUM_2", "confirmed", 0.7)
    snap = b.snapshot()
    assert snap["text_preview"] == "HI 2"
    assert [t["kind"] for t in snap["tokens"]] == ["letter", "letter", "space", "digit"]
    assert [t["display"] for t in snap["tokens"]] == ["H", "I", "␣", "2"]
    b.undo()
    assert b.snapshot()["text_preview"] == "HI"
    b.clear()
    assert b.snapshot()["text_preview"] == "" and b.undo()


def test_literal_rendering_of_spelling(client):
    r = client.post("/api/translation/gloss-to-text",
                    json={"glosses": ["FS_A", "FS_N", "FS_U", SPACE_TOKEN, "NUM_4", "NUM_2"], "use_llm": False})
    assert r.status_code == 200, r.text
    assert r.json()["text"] == "ANU 42."


def test_websocket_space_configure_and_aspect(client):
    with client.websocket_connect("/ws/recognition?aspect=1.7778") as ws:
        assert ws.receive_json()["type"] == "session"
        ws.receive_json()  # MODEL_UNTRAINED notice
        ws.send_json({"type": "configure", "camera_aspect": 1.3333})
        assert ws.receive_json() == {"type": "configured", "camera_aspect": 1.3333, "auto_speak": False}
        ws.send_json({"type": "configure", "camera_aspect": 99})
        assert ws.receive_json()["code"] == "INVALID_REQUEST"
        ws.send_json({"type": "buffer", "op": "space"})
        assert ws.receive_json()["buffer"]["tokens"] == []  # nothing to separate yet
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/recognition?aspect=abc") as ws:
            ws.receive_json()


def test_websocket_auto_speech_is_opt_in_per_session(client):
    with client.websocket_connect("/ws/recognition?speak=1") as ws:
        first = ws.receive_json()
        assert first["type"] == "session" and first["auto_speak"] is True
        ws.receive_json()  # MODEL_UNTRAINED notice
        ws.send_json({"type": "configure", "auto_speak": False})
        assert ws.receive_json()["auto_speak"] is False
    with client.websocket_connect("/ws/recognition") as ws:
        assert ws.receive_json()["auto_speak"] is False  # older clients never receive speak messages


# ---- registry: image models are comparison-only ------------------------------------------------------
def test_image_models_are_registered_but_not_deployable(tmp_path):
    reg = ModelRegistry(tmp_path)
    run = reg.run_dir("image-v001-x")
    run.mkdir(parents=True)
    for f in ("model.onnx", "metadata.json", "evaluation.json"):
        (run / f).write_text("{}")
    e = reg.register("image-v001-x", "image", 1, {})
    assert e["deployable"] is False
    with pytest.raises(RegistryError, match="comparison-only"):
        reg.deploy("image-v001-x")


# ---- real artifacts (skipped when the local model / landmark cache is absent) --------------------------
def _real_model() -> Path | None:
    reg = REPO_ROOT / "ml" / "models" / "registry.json"
    if not reg.exists():
        return None
    for m in json.loads(reg.read_text(encoding="utf-8"))["models"]:
        if "isl-alnum-mlp" in m["id"] and (REPO_ROOT / "ml" / "models" / "runs" / m["id"] / "model.onnx").exists():
            return REPO_ROOT / "ml" / "models" / "runs" / m["id"]
    return None


@pytest.mark.skipif(_real_model() is None, reason="trained alphabet/number model not present locally")
def test_real_model_rejects_random_hand_shapes_and_never_fires_without_hands():
    from ml.models.classifier import OnnxGestureClassifier

    clf = OnnxGestureClassifier(_real_model())
    assert clf.ood is not None and clf.feature_config.reference == "hands" and len(clf.labels) == 35
    eng = RecognitionEngine(EngineConfig(), clf, None, lambda g: True, camera_aspect=4 / 3)
    assert _run(eng, empty_frames(60)) == []
    rng = np.random.default_rng(0)
    emitted = 0
    for k in range(30):  # random, anatomically implausible point clouds held still
        pts = (np.array([0.45, 0.45, 0]) + rng.normal(0, 0.06, (21, 3))).round(4).tolist()
        frames = [{"t": 10_000 * k + i * 33.3, "right_hand": pts, "left_hand": None, "pose": None, "face": None}
                  for i in range(14)] + empty_frames(6, t0=10_000 * k + 500)
        emitted += sum(d.status == "accepted" for d in _run(eng, frames))
    assert emitted == 0


@pytest.mark.skipif(_real_model() is None or not (REPO_ROOT / "data" / "isl_images" / "landmarks.npz").exists(),
                    reason="landmark cache not present locally")
def test_real_model_engine_matches_offline_features_on_test_images():
    """Live engine path (frames -> features -> ONNX) agrees with the offline training features."""
    from ml.datasets.isl_images import dataset as D
    from ml.models.classifier import OnnxGestureClassifier

    clf = OnnxGestureClassifier(_real_model())
    d = D.load()
    prof = D.hand_profile(d, d.split == "train")
    te = np.flatnonzero((d.split == "test") & D.complete_mask(d, prof))[::150]
    correct = 0
    for i in te:
        frame = {"t": 0.0, "left_hand": d.left[i].tolist() if d.present[i, 0] else None,
                 "right_hand": d.right[i].tolist() if d.present[i, 1] else None, "pose": None, "face": None}
        frames = [dict(frame, t=j * 33.3) for j in range(12)]
        eng = RecognitionEngine(EngineConfig(), clf, None, lambda g: True, camera_aspect=float(d.aspect[i]))
        acc = [x for x in _run(eng, frames) if x.status == "accepted"]
        correct += bool(acc) and acc[0].gloss == d.glosses[d.y[i]]
    assert correct / len(te) > 0.9
