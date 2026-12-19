import numpy as np
import pytest

from ml.datasets.store import DatasetError, DatasetStore
from ml.preprocessing.augment import AugmentConfig, augment
from ml.preprocessing.features import (
    FeatureConfig,
    dynamic_features,
    frame_features,
    motion_energy,
    static_features,
)
from ml.preprocessing.landmarks import (
    FACE_POINTS,
    PRESENT_LEFT,
    PRESENT_RIGHT,
    LandmarkFrame,
    LandmarkSequence,
    mirror_sequence,
)
from ml.preprocessing.splits import make_split

from .synth import dynamic_frames, empty_frames, static_frames


def test_frame_parsing_rejects_garbage_and_accepts_face_mesh():
    f = LandmarkFrame.from_dict({"t": 1, "right_hand": [[0.1, 0.2, 0.0]] * 21, "left_hand": [[1, 2]] * 5,
                                 "pose": None, "face": [[0.5, 0.5, 0.0]] * 478})
    assert f.right_hand is not None and f.left_hand is None
    assert f.face is not None and f.face.shape == (FACE_POINTS, 3)
    bad = LandmarkFrame.from_dict({"t": 1, "right_hand": [[float("nan"), 0, 0]] * 21})
    assert bad.right_hand is None  # invalid landmarks are treated as missing, never as data
    far = LandmarkFrame.from_dict({"t": 1, "right_hand": [[50, 50, 0]] * 21})
    assert far.right_hand is None


def test_feature_dims_and_missing_masks():
    cfg = FeatureConfig()
    seq = LandmarkSequence.from_dicts(static_frames("A", 10))
    f = frame_features(seq, cfg)
    assert f.shape == (10, cfg.frame_dim)
    assert np.all(f[:, 0] == 1.0)          # dominant hand present flag
    assert np.all(f[:, 68] == 0.0)         # non-dominant hand absent -> zero + flag 0
    assert np.all(np.isfinite(f))
    x = static_features(seq, cfg)
    assert x.shape == (cfg.static_dim,)
    with pytest.raises(ValueError):
        static_features(LandmarkSequence.from_dicts(empty_frames(5)), cfg)


def test_scale_and_translation_invariance_of_hand_shape():
    cfg = FeatureConfig(use_pose=False, use_face=False)
    a = LandmarkSequence.from_dicts(static_frames("C", 5, cx=0.3, cy=0.3))
    b = LandmarkSequence.from_dicts(static_frames("C", 5, cx=0.6, cy=0.5))
    fa, fb = frame_features(a, cfg), frame_features(b, cfg)
    shape = slice(1, 61)
    assert np.allclose(fa[:, shape], fb[:, shape], atol=0.1)


def test_left_dominant_canonicalization_matches_mirrored_right():
    cfg = FeatureConfig()
    right = LandmarkSequence.from_dicts(static_frames("D", 8))
    left = mirror_sequence(right)
    assert left.present[:, PRESENT_LEFT].all() and not left.present[:, PRESENT_RIGHT].any()
    np.testing.assert_allclose(static_features(right, cfg, "right"), static_features(left, cfg, "left"), atol=1e-5)


def test_dynamic_features_and_motion():
    cfg = FeatureConfig()
    seq = LandmarkSequence.from_dicts(dynamic_frames("wave", 25))
    x = dynamic_features(seq, cfg)
    assert x.shape == (cfg.sequence_length, cfg.dynamic_dim)
    e_move = motion_energy(seq)
    e_still = motion_energy(LandmarkSequence.from_dicts(static_frames("A", 25)))
    assert e_move[1:].mean() > 5 * e_still[1:].mean()


def test_augmentation_preserves_shape_and_masks():
    rng = np.random.default_rng(1)
    seq = LandmarkSequence.from_dicts(dynamic_frames("circle", 30))
    out = augment(seq, rng, AugmentConfig(), dynamic=True)
    assert out.left_hand.shape[1:] == (21, 3)
    assert out.hand_frame_count() > 0
    assert np.all(out.left_hand[~out.present[:, PRESENT_LEFT]] == 0)


def test_signer_independent_split_has_no_overlap():
    labels = np.array(["A", "B"] * 30)
    signers = np.array([f"s{i % 5}" for i in range(60)])
    sp = make_split(labels, signers, seed=3)
    assert sp.signer_independent
    sets = [set(signers[idx]) for idx in (sp.train, sp.val, sp.test)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    # deterministic
    sp2 = make_split(labels, signers, seed=3)
    assert np.array_equal(sp.test, sp2.test)
    few = make_split(labels, np.array(["s0"] * 60), seed=3)
    assert not few.signer_independent and few.strategy == "stratified_random"


def test_dataset_store_versioning(tmp_path):
    store = DatasetStore(tmp_path)
    seq = LandmarkSequence.from_dicts(static_frames("A", 10))
    m = store.add_sample(seq, "HELLO", "static", "s01")
    assert store.load_sequence(m.id, verify_hash=m.sha256).hand_frame_count() == 10
    v = store.create_version("first")
    assert v["version"] == "v0001" and v["n_samples"] == 1
    with pytest.raises(DatasetError):
        store.add_sample(LandmarkSequence.from_dicts(empty_frames(10)), "HELLO", "static", "s01")
    with pytest.raises(DatasetError):
        store.add_sample(seq, "HELLO", "static", "bad id!")
    assert store.delete_sample(m.id)
    assert store.load_version("latest")["n_samples"] == 1  # frozen version unaffected
