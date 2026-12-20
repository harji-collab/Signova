"""Bulk image-dataset import -> landmark MLP: Sign Dictionary mapping, rejection reporting,
leakage-safe splits, training/serving feature parity, training to ONNX + registry, API contract.

MediaPipe is NOT run in the fast tests: the images are random-noise files and a TEST-ONLY fake
detector returns synthetic hand landmarks (backend/tests/synth.py) chosen by class folder, so the
pipeline logic is tested deterministically. Real MediaPipe extraction through the API is covered
by a slow test that is skipped when the hand model file is absent.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.app.services.recognition.engine import EngineConfig, predict_once
from ml.collection.extractor import DEFAULT_MODEL_DIR
from ml.datasets.isl_images import dataset as D
from ml.datasets.isl_images import extract, importer
from ml.datasets.isl_images.splitting import make_image_split
from ml.evaluation.metrics import classification_report
from ml.models.classifier import OnnxGestureClassifier
from ml.models.registry import ModelRegistry
from ml.preprocessing.features import static_features
from ml.preprocessing.landmarks import LandmarkSequence
from ml.training.trainer import fit_temperature
from ml.vocabulary import NONE_LABEL, Vocabulary

from .synth import SHAPES, hand

# class folder -> (shape of hand 1, shape of hand 2 or None)
SHAPE_OF = {"A": ("A", None), "B": ("B", None), "thank you": ("C", "D"), "7": ("D", None)}
GLOSS_OF = {"A": "FS_A", "B": "FS_B", "thank you": "THANK_YOU", "7": "NUM_7"}


def _png(path: Path, size: int = 64, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(path)


def make_dataset(root: Path, per_class: int = 24, signers: list[str] | None = None) -> Path:
    seed = 0
    for folder in SHAPE_OF:
        for i in range(per_class):
            sub = root / folder / (signers[i % len(signers)] if signers else "")
            _png(sub / f"img_{i:03d}.png", seed=seed)
            seed += 1
    return root


def _class_folder(p: Path) -> str:
    return p.parent.name if p.parent.name in SHAPE_OF else p.parent.parent.name


def _sample_hands(folder: str, rng: np.random.Generator, two: bool = True):
    s0, s1 = SHAPE_OF[folder]
    cx, cy, size = rng.uniform(0.3, 0.45), rng.uniform(0.35, 0.6), rng.uniform(0.07, 0.1)
    h0 = np.asarray(hand(cx, cy, SHAPES[s0], size=size, rot_deg=rng.uniform(-10, 10), rng=rng), np.float32)
    h1 = (np.asarray(hand(cx + 0.25, cy, SHAPES[s1], size=size, rng=rng), np.float32)
          if s1 and two else None)
    return h0, h1


def fake_init(cfg: dict) -> None:
    pass


def fake_extract(path: str) -> dict:
    """TEST-ONLY stand-in for MediaPipe: synthetic landmarks for the image's class folder."""
    p = Path(path)
    folder = _class_folder(p)
    rng = np.random.default_rng(int(hashlib.md5(f"{folder}/{p.name}".encode()).hexdigest()[:8], 16))
    out = {"pts": np.zeros((2, 21, 3), np.float32), "n": 0, "label": ["", ""], "score": [0.0, 0.0],
           "side": ["", ""], "w": 64, "h": 64, "error": ""}
    if "nohand" in p.name:
        return out
    h0, h1 = _sample_hands(folder, rng, two="onehand" not in p.name)
    out["pts"][0], out["n"], out["label"][0], out["side"][0], out["score"][0] = h0, 1, "Left", "right", 0.9
    if h1 is not None:
        out["pts"][1], out["n"], out["label"][1], out["side"][1], out["score"][1] = h1, 2, "Right", "left", 0.9
    return out


def _import(root: Path, images_dir: Path, settings, monkeypatch, **settings_kw) -> Path:
    model = images_dir.parent / "fake_hand_landmarker.task"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"test model placeholder")
    real_cfg = extract.default_cfg
    monkeypatch.setattr(extract, "default_cfg", lambda up=0, md=0.5: {**real_cfg(up, md), "model_path": str(model)})
    monkeypatch.setattr(extract, "_init", fake_init)
    monkeypatch.setattr(extract, "_extract", fake_extract)
    vocab = Vocabulary(settings.vocabulary_path)
    work = images_dir / "test-set"
    importer.prepare(root, vocab, "test-set", work, "test set", settings={"workers": 1, **settings_kw})
    assert importer.run(work) == 0, (work / "progress.json").read_text()
    return work


# ---- Sign Dictionary mapping ---------------------------------------------------------------------
def test_folders_map_to_sign_dictionary(settings):
    vocab = Vocabulary(settings.vocabulary_path)
    names = ["A", "7", "thanks", "Hello", "_NONE", "Mystery Sign", "Folder X", "???"]
    folders = [{"folder": n, "images": 3, "non_image_files": 0, "signer_dirs": []} for n in names]
    out = {c["folder"]: c for c in importer.resolve_classes(folders, vocab, mapping={"Folder X": "help"})}
    assert (out["A"]["gloss"], out["A"]["mapping_source"]) == ("FS_A", "letter/number")
    assert out["7"]["gloss"] == "NUM_7"
    assert (out["thanks"]["gloss"], out["thanks"]["mapping_source"]) == ("THANK_YOU", "english")
    assert (out["Hello"]["gloss"], out["Hello"]["mapping_source"]) == ("HELLO", "gloss")
    assert out["_NONE"]["gloss"] == NONE_LABEL and out["_NONE"]["usable"]
    assert (out["Folder X"]["gloss"], out["Folder X"]["mapping_source"]) == ("HELP", "explicit")
    assert out["Mystery Sign"]["gloss"] is None and out["Mystery Sign"]["suggested_gloss"] == "MYSTERY_SIGN"
    assert out["???"]["gloss"] is None
    # strict mode: a known but unvalidated sign is mapped, but not trainable until validated
    assert not out["A"]["usable"] and "validate" in out["A"]["reason"]
    added = importer.resolve_classes([folders[5]], vocab, add_missing=True)[0]
    assert added["gloss"] == "MYSTERY_SIGN" and added["added_to_dictionary"]
    assert vocab.get("MYSTERY_SIGN").validation.status == "unvalidated"
    assert not vocab.is_usable("MYSTERY_SIGN")


# ---- import: rejection + failure reporting ---------------------------------------------------------
def test_import_rejects_bad_files_and_reports_failed_detections(tmp_path, settings, monkeypatch):
    root = make_dataset(tmp_path / "src")
    (root / "A" / "notes.txt").write_text("not an image")
    _png(root / "A" / "tiny.png", size=16, seed=500)
    (root / "A" / "broken.png").write_bytes((root / "A" / "img_000.png").read_bytes()[:60])
    shutil.copy(root / "A" / "img_001.png", root / "A" / "copy.png")          # exact duplicate
    shutil.copy(root / "B" / "img_002.png", root / "A" / "conflict.png")      # same image, two signs
    _png(root / "B" / "nohand_1.png", seed=501)
    _png(root / "thank you" / "onehand_1.png", seed=502)
    _png(root / "Mystery" / "x.png", seed=503)
    before = sorted(p.name for p in root.rglob("*"))

    work = _import(root, tmp_path / "imports", settings, monkeypatch)
    rep = json.loads((work / "import_report.json").read_text(encoding="utf-8"))
    t = rep["totals"]
    assert (t["invalid_images"], t["duplicates_removed"], t["label_conflicts"]) == (2, 1, 2)
    assert (t["skipped_files"], t["no_hand_detected"], t["incomplete_detections"]) == (1, 1, 1)
    with open(work / "rejected.csv", encoding="utf-8") as fh:
        cats = Counter(r["category"] for r in csv.DictReader(fh))
    assert cats == {"not_image": 1, "too_small": 1, "invalid_image": 1, "duplicate": 1, "label_conflict": 2,
                    "no_hand": 1, "incomplete": 1}
    assert [c["folder"] for c in rep["classes"] if not c["gloss"]] == ["Mystery"]
    thank = next(c for c in rep["classes"] if c["folder"] == "thank you")
    assert (thank["gloss"], thank["hands"], thank["incomplete"]) == ("THANK_YOU", "two", 1)
    # output is in the format the existing training code reads
    d = D.load(work)
    assert sorted(d.glosses) == sorted(GLOSS_OF.values()) and len(d.rel) == t["accepted_images"]
    assert set(np.unique(d.split)) <= {"train", "val", "test"}
    assert rep["split"]["strategy"] == "near_duplicate_groups"
    assert rep["split"]["leakage_check"]["test_near_duplicate_of_train_fraction"] == 0.0
    # the source folder is read in place, never modified
    assert sorted(p.name for p in root.rglob("*")) == before


def test_signer_subfolders_give_signer_independent_split(tmp_path, settings, monkeypatch):
    root = make_dataset(tmp_path / "src", per_class=10, signers=["s1", "s2", "s3", "s4", "s5"])
    work = _import(root, tmp_path / "imports", settings, monkeypatch)
    rep = json.loads((work / "import_report.json").read_text(encoding="utf-8"))
    assert rep["split"]["strategy"] == "signer_holdout" and rep["split"]["signer_independent"]
    idx = np.load(work / "index.npz")
    split = np.load(work / "split.npz")["split"]
    groups = {s: set(idx["signer"][split == s].tolist()) for s in ("train", "val", "test")}
    assert all(groups.values())
    assert not (groups["train"] & groups["val"] or groups["train"] & groups["test"] or groups["val"] & groups["test"])


# ---- split strategies ---------------------------------------------------------------------------------
def test_video_frames_use_adaptive_block_split_with_guards():
    rng = np.random.default_rng(0)
    rel = np.array([f"{c}/{i}.jpg" for c in "AB" for i in range(400)])
    label = np.repeat([0, 1], 400)
    thumb = np.clip(np.concatenate([np.cumsum(rng.normal(0, 1, (400, 256)), axis=0) * 0.2 + 120] * 2), 0, 255)
    dhash = rng.integers(0, 2**63, len(rel), dtype=np.uint64)
    split, info = make_image_split(rel, label, np.full(len(rel), ""), dhash, np.ones(len(rel), bool),
                                   thumb=thumb.astype(np.uint8))
    assert info["strategy"] == "frame_blocks" and info["block"] == 66
    assert "near_identical_threshold" in info["leakage_check"]
    for c in (0, 1):
        s = split[label == c]  # already in frame order
        assert {"train", "val", "test"} <= set(s)
        real = [x for x in s if x != "guard"]
        # consecutive non-guard frames from different splits only occur across a guard band
        for a, b in zip(s[:-1], s[1:]):
            assert a == b or "guard" in (a, b)
        assert real


def test_near_duplicates_never_straddle_splits():
    rng = np.random.default_rng(1)
    base = rng.integers(0, 2**63, 40, dtype=np.uint64)
    dhash = np.concatenate([base ^ np.uint64(1 << k) for k in (0, 7, 20, 33)])  # 4 near-identical copies each
    group = np.tile(np.arange(40), 4)
    label = (group % 2).astype(np.int64)
    rel = np.array([f"c{label[i]}/photo_{i}.png" for i in range(len(dhash))])
    split, info = make_image_split(rel, label, np.full(len(rel), ""), dhash, np.ones(len(rel), bool))
    assert info["strategy"] == "near_duplicate_groups"
    for g in range(40):
        assert len(set(split[group == g])) == 1
    assert info["leakage_check"]["test_near_duplicate_of_train_fraction"] == 0.0
    assert info["leakage_check"]["random_split_baseline_fraction"] > 0.5


# ---- training / serving parity -------------------------------------------------------------------------
def test_training_features_equal_live_engine_features():
    """Imported-image features (training path) == features the live engine computes from browser frames."""
    rng = np.random.default_rng(3)
    h0, h1 = _sample_hands("thank you", rng)
    aspect = 4 / 3
    left, right = h1 / np.array([aspect, 1, aspect], np.float32), h0 / np.array([aspect, 1, aspect], np.float32)
    d = D.LandmarkData(rel=np.array(["x/0.png"]), y=np.array([0]), glosses=["THANK_YOU"], split=np.array(["test"]),
                       n_hands=np.array([2]), left=left[None], right=right[None], present=np.array([[True, True]]),
                       aspect=np.array([aspect], np.float32), hand_score=np.ones((1, 2), np.float32))
    L, R = D.aspect_corrected(d, np.array([0]))
    x_train = D.features_from_arrays(L, R, d.present, 1.0, D.HANDS_CONFIG)[0]
    for lh, rh in ((left, right), (right, left)):  # the browser's left/right assignment does not matter
        frames = [{"t": j * 33.3, "left_hand": lh.tolist(), "right_hand": rh.tolist(), "pose": None, "face": None}
                  for j in range(8)]
        seq = LandmarkSequence.from_dicts(frames)
        seq.meta["aspect"] = aspect
        assert np.allclose(static_features(seq, D.HANDS_CONFIG), x_train, atol=1e-5)


def test_temperature_is_not_sharpened_when_validation_is_perfectly_separated():
    y = np.array([0, 1] * 20)
    separated = np.where(np.eye(2)[y] > 0, 8.0, 0.0)
    assert fit_temperature(separated, y) == 1.0
    rng = np.random.default_rng(0)
    noisy = separated + rng.normal(0, 4.0, separated.shape)
    assert fit_temperature(noisy, y) != 1.0


def test_macro_metrics_average_only_tested_classes():
    rep = classification_report(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]), ["A", "B", "C"])
    assert rep["metrics"]["macro_f1"] == 1.0
    assert rep["per_class"][2]["support"] == 0


def test_none_prediction_is_a_miss_but_not_a_scored_class():
    """A sign rejected as _NONE lowers that sign's recall; _NONE itself is not averaged in."""
    rep = classification_report(np.array([0, 0, 1, 1]), np.array([0, 2, 1, 1]), ["A", "B", NONE_LABEL])
    m = rep["metrics"]
    assert m["accuracy"] == 0.75
    assert m["macro_recall"] == 0.75 and m["macro_precision"] == 1.0  # averaged over A and B only


# ---- external-set protocol, augmentation, unknown-sign gate ----------------------------------------------
def test_external_partition_halves_each_source_and_is_deterministic():
    from ml.datasets.isl_images.splitting import external_partition

    rel = np.array([f"C/{i:03d}.jpg" for i in range(10)] + [f"C/{i} copy.jpg" for i in range(100, 106)]
                   + [f"I/{i:03d}.jpg" for i in range(5)] + ["C/0.jpg", "C/1.jpg"])
    label = np.array([0] * 16 + [1] * 5 + [0, 0])
    split = np.array(["external"] * 21 + ["train", "test"])
    p = external_partition(rel, label, split)
    assert np.array_equal(p, external_partition(rel, label, split))
    assert list(p[-2:]) == ["", ""]  # non-external rows untouched
    assert list(p[:10]) == ["external_dev"] * 5 + ["external_sealed"] * 5  # padded frames: contiguous halves
    assert list(p[10:16]) == ["external_dev"] * 3 + ["external_sealed"] * 3  # "N copy" files: their own halves
    assert list(p[16:21]) == ["external_dev"] * 3 + ["external_sealed"] * 2


def _hands(n: int, rng: np.random.Generator, shapes=("A", "B", "D")):
    """n synthetic two-hand / one-hand configurations (aspect-corrected), with labels."""
    L = np.zeros((n, 21, 3), np.float32)
    R = np.zeros((n, 21, 3), np.float32)
    P = np.zeros((n, 2), bool)
    y = rng.integers(0, len(shapes), n)
    for i in range(n):
        cx, cy = rng.uniform(0.35, 0.5), rng.uniform(0.4, 0.6)
        R[i] = hand(cx, cy, SHAPES[shapes[y[i]]], size=0.09, rot_deg=rng.uniform(-8, 8), rng=rng)
        P[i, 1] = True
        if shapes[y[i]] == "A":  # one two-handed sign
            L[i] = hand(cx + 0.22, cy, SHAPES["C"], size=0.09, rng=rng)
            P[i, 0] = True
    return L, R, P, y


def test_realistic_augmentation_is_plausible_and_never_drops_a_hand():
    rng = np.random.default_rng(0)
    L, R, P, _ = _hands(300, rng)
    x0 = D.features_from_arrays(L, R, P, 1.0)
    L1, R1, P1 = D.augment_realistic(L, R, P, rng, **{k: 0.0 for k in D.REALISTIC})
    assert np.allclose(D.features_from_arrays(L1, R1, P1, 1.0), x0, atol=1e-5)  # zero magnitude = identity
    L2, R2, P2, mir = D.augment_realistic(L, R, P, rng, return_mirror=True)
    assert (P2.sum(1) == P.sum(1)).all() and 0.3 < mir.mean() < 0.7
    assert np.isfinite(D.features_from_arrays(L2, R2, P2, 1.0)).all()
    # articulation is a rigid rotation of each finger about its base joint: bone lengths are kept
    only_bend = {**{k: 0.0 for k in D.REALISTIC}, "bend_deg": 8.0}
    L3, R3, _ = D.augment_realistic(L, R, P, rng, **only_bend)
    bone = lambda H: np.linalg.norm(H[:, 7] - H[:, 6], axis=1)  # noqa: E731
    assert np.allclose(bone(R3), bone(R), rtol=1e-4) and not np.allclose(R3, R)
    # mirroring twice is the identity
    once = D.geometric_transform(L, R, P, mirror=True)
    assert np.allclose(D.features_from_arrays(*D.geometric_transform(*once, mirror=True), 1.0), x0, atol=1e-5)


def test_drop_one_hand_only_uses_two_hand_detections():
    rng = np.random.default_rng(1)
    L, R, P, _ = _hands(200, rng)
    l, r, p, src = D.drop_one_hand(L, R, P, rng)
    assert len(src) == int(P.all(1).sum()) and (p.sum(1) == 1).all()
    assert np.all(l[~p[:, 0]] == 0) and np.all(r[~p[:, 1]] == 0)


def test_unknown_sign_gate_accepts_what_the_classifier_was_trained_to_accept():
    """Regression: the first gate was fitted on raw images only while the classifier was trained
    mirror-invariant, so it rejected ~99 % of correctly classified mirrored signs."""
    from ml.training.train_isl_landmarks import fit_unknown_sign_gate

    rng = np.random.default_rng(2)
    L, R, P, y = _hands(900, rng)
    Lv, Rv, Pv, _ = _hands(300, rng)
    X, Xv = D.features_from_arrays(L, R, P, 1.0), D.features_from_arrays(Lv, Rv, Pv, 1.0)
    Lt, Rt, Pt, _ = _hands(300, rng)
    mirrored = D.features_from_arrays(*D.geometric_transform(Lt, Rt, Pt, mirror=True), 1.0)
    plain, _ = fit_unknown_sign_gate("plain", "realistic", (X, y, L, R, P), (Xv, Lv, Rv, Pv), 0.95, 0)
    aug, desc = fit_unknown_sign_gate("augmented", "realistic", (X, y, L, R, P), (Xv, Lv, Rv, Pv), 0.95, 0)
    assert plain.is_known(mirrored).mean() < 0.5
    assert aug.is_known(mirrored).mean() > 0.85 and "mirrored" in desc
    assert aug.is_known(D.features_from_arrays(Lt, Rt, Pt, 1.0)).mean() > 0.85
    noise = rng.normal(0, 3, (200, X.shape[1])).astype(np.float32)  # not a hand at all
    assert aug.is_known(noise).mean() < 0.05


def test_one_handed_lookalikes_only_flag_views_that_are_a_one_handed_sign():
    """Regression: v005's broad 'region' filter dropped 97 % of the real one-hand negatives. Only a
    single hand inside the normal spacing of a one-handed sign (or its mirror image) may be left out."""
    from ml.training.train_isl_landmarks import OneHandedLookalikes

    rng = np.random.default_rng(3)

    def single(shape: str, n: int, rot: float = 8.0):
        R = np.stack([hand(rng.uniform(0.35, 0.5), rng.uniform(0.4, 0.6), SHAPES[shape], size=0.09,
                           rot_deg=rng.uniform(-rot, rot), rng=rng) for _ in range(n)]).astype(np.float32)
        P = np.zeros((n, 2), bool)
        P[:, 1] = True
        return np.zeros_like(R), R, P

    LB, RB, PB = single("B", 200)
    LD, RD, PD = single("D", 200)
    lk = OneHandedLookalikes(np.concatenate([LB, LD]), np.concatenate([RB, RD]), np.concatenate([PB, PD]),
                             np.repeat([0, 1], 200))
    same, near = lk.check(*single("D", 100))                  # one hand of a two-handed sign that IS "D"
    assert same.mean() > 0.8 and (near[same] == 1).all()
    assert lk.check(*D.geometric_transform(*single("D", 100), mirror=True))[0].mean() > 0.8  # other hand
    assert lk.check(*single("C", 100))[0].mean() == 0          # a different hand shape is a usable negative
    assert lk.check(*single("A", 100))[0].mean() == 0          # a fist is close to D, but not inside it


def test_convention_flags_point_at_one_dominant_other_sign():
    from ml.evaluation.external_audit import convention_flags

    rows = {"FS_V": {"detected": 42, "predicted_as": {"NUM_2": 37, "NUM_8": 5}},
            "FS_C": {"detected": 56, "predicted_as": {"FS_U": 27, "FS_R": 10}},
            "FS_O": {"detected": 5, "predicted_as": {"FS_U": 5}}}
    assert convention_flags(rows) == [{"external_class": "FS_V", "predicted_as": "NUM_2", "share": 0.881}]


# ---- end-to-end: import -> train -> ONNX + labels -> registry -> live engine ------------------------
@pytest.mark.slow
def test_imported_images_train_to_onnx_registry_and_live_engine(tmp_path, settings, monkeypatch):
    from ml.training import train_isl_landmarks

    root = make_dataset(tmp_path / "src", per_class=60)
    work = _import(root, tmp_path / "imports", settings, monkeypatch)
    vocab = Vocabulary(settings.vocabulary_path)
    for g in GLOSS_OF.values():
        vocab.set_validation(g, "validated", "test-suite", "unit-test fixture")
    models = tmp_path / "models"
    model_id = "static-v001-img-test"
    # batch 32: ~140 training images need enough optimiser steps in 20 epochs to converge
    code = train_isl_landmarks.main(["--work", str(work), "--models-dir", str(models), "--vocabulary",
                                     str(settings.vocabulary_path), "--epochs", "20", "--patience", "6",
                                     "--batch-size", "32", "--device", "cpu", "--min-per-class", "5",
                                     "--model-id", model_id, "--samples-dir", ""])
    assert code == 0
    run = models / "runs" / model_id
    for f in ("model.onnx", "labels.json", "ood.npz", "metadata.json", "evaluation.json", "progress.json"):
        assert (run / f).exists(), f
    ev = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))
    assert {"accuracy", "macro_precision", "macro_recall", "macro_f1"} <= set(ev["metrics"])
    assert ev["metrics"]["accuracy"] > 0.9  # synthetic, clearly separable test shapes
    assert all("val_macro_f1" in h for h in ev["training_history"])
    assert json.loads((run / "progress.json").read_text(encoding="utf-8"))["phase"] == "done"
    labels = json.loads((run / "labels.json").read_text(encoding="utf-8"))
    assert labels["labels"] == ev["confusion_matrix"]["labels"]
    assert next(c for c in labels["classes"] if c["gloss"] == "THANK_YOU")["source_folders"] == ["thank you"]
    # THANK_YOU is two-handed: one-hand views of it are learned as _NONE (never emitted)
    assert labels["labels"][-1] == NONE_LABEL and "two-handed" in labels["classes"][-1]["learned_from"]
    none_class = ev["unknown_sign_rejection"]["none_class"]
    assert none_class["one_hand_copies"] > 0
    # one hand of THANK_YOU (shapes C + D) showing only D is exactly the one-handed NUM_7: such copies
    # must be left out of _NONE, otherwise NUM_7 itself would become unrecognisable. Copies showing only
    # C (no one-handed sign looks like it) stay.
    left_out = none_class["left_out_as_one_handed_lookalikes"]
    assert left_out["copies"] > 0 and left_out["pairs"] == {"THANK_YOU (one hand) ~ NUM_7": left_out["copies"]}
    assert next(c for c in ev["per_class"] if c["label"] == "NUM_7")["recall"] > 0.9
    # the unknown-sign gate accepts the variation the classifier was trained on (mirrored hands)
    assert ev["robustness"]["mirrored"]["gate_accepts"] > 0.8
    assert ev["live_decision_rule"]["engine"].startswith("backend.app.services.recognition.engine")
    assert ev["external_domain_shift"]["sealed_half"]["evaluated"] is False

    reg = ModelRegistry(models)
    entry = reg.get(model_id)
    assert (entry["status"], entry["source"], entry["image_dataset"]) == ("candidate", "images", "test-set")
    reg.deploy(model_id)
    clf = OnnxGestureClassifier(run)
    assert clf.ood is not None and clf.hands_required["THANK_YOU"] == 2

    # live engine on browser-format frames of a fresh two-handed sample
    h0, h1 = _sample_hands("thank you", np.random.default_rng(12345))
    frames = [{"t": j * 33.3, "left_hand": h1.tolist(), "right_hand": h0.tolist(), "pose": None, "face": None}
              for j in range(8)]
    d = predict_once(LandmarkSequence.from_dicts(frames), "static", clf, None, EngineConfig(), vocab.is_usable,
                     camera_aspect=1.0)
    assert (d.status, d.gloss) == ("accepted", "THANK_YOU"), d.to_dict()
    # only one hand of it visible: never emitted as a sign
    one = [{**f, "left_hand": None} for f in frames]
    d1 = predict_once(LandmarkSequence.from_dicts(one), "static", clf, None, EngineConfig(), vocab.is_usable,
                      camera_aspect=1.0)
    assert d1.status == "unknown", d1.to_dict()


@pytest.mark.slow
def test_training_excludes_unvalidated_signs(tmp_path, settings, monkeypatch):
    from ml.training import train_isl_landmarks

    work = _import(make_dataset(tmp_path / "src", per_class=30), tmp_path / "imports", settings, monkeypatch)
    vocab = Vocabulary(settings.vocabulary_path)
    vocab.set_validation("FS_A", "validated", "test-suite", "unit-test fixture")
    args = ["--work", str(work), "--models-dir", str(tmp_path / "m"), "--vocabulary", str(settings.vocabulary_path),
            "--epochs", "3", "--device", "cpu", "--min-per-class", "5", "--no-register", "--samples-dir", ""]
    assert train_isl_landmarks.main(args) == 2  # only one validated sign: refuses to train
    vocab.set_validation("NUM_7", "validated", "test-suite", "unit-test fixture")
    assert train_isl_landmarks.main(args) == 0
    # the refused attempt keeps its own run folder (progress.json = failed) when the clock ticked over
    run = next(p for p in (tmp_path / "m" / "runs").iterdir() if (p / "evaluation.json").exists())
    ev = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))
    assert ev["confusion_matrix"]["labels"] == ["FS_A", "NUM_7"]
    assert any("FS_B" in x for x in ev["excluded_classes"])


# ---- API ---------------------------------------------------------------------------------------------------
def test_image_import_api_rejects_bad_requests(client, tmp_path):
    r = client.post("/api/datasets/images/import", json={"root_path": "relative/dir"})
    assert (r.status_code, r.json()["error"]["code"]) == (422, "INVALID_PATH")
    r = client.post("/api/datasets/images/import", json={"root_path": str(tmp_path / "missing")})
    assert (r.status_code, r.json()["error"]["code"]) == (422, "INVALID_PATH")
    _png(tmp_path / "nosigns" / "Mystery Thing" / "a.png")
    r = client.post("/api/datasets/images/import", json={"root_path": str(tmp_path / "nosigns")})
    assert (r.status_code, r.json()["error"]["code"]) == (422, "IMPORT_REJECTED")
    assert r.json()["error"]["details"]["classes"][0]["gloss"] is None
    assert client.get("/api/datasets/images").json() == []
    assert client.get("/api/datasets/images/Bad_ID").status_code == 404
    r = client.post("/api/training/start", json={"kind": "dynamic", "source": "images", "image_dataset": "x-1"})
    assert r.status_code == 422
    assert client.post("/api/training/start", json={"kind": "static", "source": "images"}).status_code == 422
    r = client.post("/api/training/start", json={"kind": "static", "source": "images", "image_dataset": "nope-1"})
    assert r.status_code == 404


@pytest.mark.slow
@pytest.mark.skipif(not (DEFAULT_MODEL_DIR / "hand_landmarker.task").exists(),
                    reason="MediaPipe hand model not downloaded (scripts/download_assets.py)")
def test_image_import_api_runs_mediapipe_and_reports_images_without_hands(client, tmp_path):
    root = tmp_path / "plain"
    for k, folder in enumerate(("A", "B")):
        for i in range(5):
            p = root / folder / f"{i}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (96, 96), (20 + 40 * i + k, 90, 140)).save(p)  # no hand in these images
    r = client.post("/api/datasets/images/import", json={"root_path": str(root), "name": "plain", "workers": 1})
    assert r.status_code == 202, r.text
    ds = r.json()["id"]
    for _ in range(240):
        d = client.get(f"/api/datasets/images/{ds}").json()
        if d["status"] != "running":
            break
        time.sleep(0.5)
    assert d["status"] == "succeeded", d
    assert d["totals"]["no_hand_detected"] == 10 and d["totals"]["usable_for_training"] == 0
    assert not d["readiness"]["ready"]
    rej = client.get(f"/api/datasets/images/{ds}/rejected", params={"category": "no_hand"}).json()
    assert rej["total"] == 10 and rej["items"][0]["severity"] == "flagged"
    assert client.delete(f"/api/datasets/images/{ds}").status_code == 200
    assert len(list(root.rglob("*.png"))) == 10  # source images untouched
