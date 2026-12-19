"""Dataset version -> feature arrays (used by training/evaluation; also runnable standalone).

    python -m ml.preprocessing.preprocess --kind static --dataset-version latest --out data/features_static.npz
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ml.datasets.store import DatasetError, DatasetStore
from ml.preprocessing.augment import AugmentConfig, augment
from ml.preprocessing.features import FeatureConfig, dynamic_features, static_features
from ml.preprocessing.landmarks import LandmarkSequence
from ml.vocabulary import NONE_LABEL, Vocabulary

ROOT = Path(__file__).resolve().parents[2]


class InsufficientDataError(DatasetError):
    """Raised when the dataset cannot support honest training (exit code 2 in CLIs)."""


@dataclass
class LoadedDataset:
    version: str
    kind: str
    labels: list[str]
    sequences: list[LandmarkSequence]
    y: np.ndarray
    signers: np.ndarray
    dominant: list[str]
    sample_ids: list[str]
    warnings: list[str] = field(default_factory=list)


def load_dataset(store: DatasetStore, version: str, kind: str, vocabulary: Vocabulary,
                 allow_unvalidated: bool = False, min_per_class: int = 10) -> LoadedDataset:
    manifest = store.load_version(version)
    warnings: list[str] = []
    samples = [s for s in manifest["samples"] if s["kind"] == kind]
    usable = []
    for s in samples:
        lab = s["label"]
        ok = lab == NONE_LABEL or vocabulary.is_usable(lab) or (allow_unvalidated and vocabulary.get(lab))
        if not ok:
            warnings.append(f"skipped sample {s['id'][:8]}: label {lab} is not validated")
            continue
        usable.append(s)
    counts = Counter(s["label"] for s in usable)
    keep = {lab for lab, n in counts.items() if n >= min_per_class}
    for lab, n in sorted(counts.items()):
        if lab not in keep:
            warnings.append(f"label {lab} excluded: {n} < {min_per_class} {kind} samples")
    real = sorted(lab for lab in keep if lab != NONE_LABEL)
    if len(real) < 2:
        raise InsufficientDataError(
            f"dataset {manifest['version']} has {len(real)} sign(s) with >= {min_per_class} {kind} samples; "
            f"at least 2 are required. Record more samples (see docs/ML_PIPELINE.md).")
    labels = real + ([NONE_LABEL] if NONE_LABEL in keep else [])
    index = {lab: i for i, lab in enumerate(labels)}
    seqs, y, signers, dom, ids = [], [], [], [], []
    for s in usable:
        if s["label"] not in index:
            continue
        try:
            seq = store.load_sequence(s["id"], verify_hash=s["sha256"])
        except KeyError as exc:
            raise DatasetError(f"sample {s['id']} from {manifest['version']} was deleted; create a new dataset "
                               "version") from exc
        seqs.append(seq)
        y.append(index[s["label"]])
        signers.append(s["signer_id"])
        dom.append(s.get("dominant_hand", "right"))
        ids.append(s["id"])
    return LoadedDataset(manifest["version"], kind, labels, seqs, np.asarray(y, np.int64),
                         np.asarray(signers), dom, ids, warnings)


def featurize(seq: LandmarkSequence, kind: str, cfg: FeatureConfig, dominant: str) -> np.ndarray:
    if kind == "static":
        return static_features(seq, cfg, dominant)  # type: ignore[arg-type]
    return dynamic_features(seq, cfg, dominant)  # type: ignore[arg-type]


def build_arrays(ds: LoadedDataset, idx: np.ndarray, cfg: FeatureConfig, aug: AugmentConfig | None,
                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    """Features for the given sample indices (+ augmented copies if aug). Returns X, y, n_failed."""
    xs, ys, failed = [], [], 0
    for i in idx:
        seq, dom = ds.sequences[i], ds.dominant[i]
        variants = [seq]
        if aug is not None and aug.copies > 0:
            variants += [augment(seq, rng, aug, dynamic=ds.kind == "dynamic") for _ in range(aug.copies)]
        for v in variants:
            try:
                xs.append(featurize(v, ds.kind, cfg, dom))
                ys.append(ds.y[i])
            except ValueError:
                failed += 1  # e.g. augmentation dropped all hand frames
    if not xs:
        shape = (0, cfg.static_dim) if ds.kind == "static" else (0, cfg.sequence_length, cfg.dynamic_dim)
        return np.zeros(shape, np.float32), np.zeros((0,), np.int64), failed
    return np.stack(xs).astype(np.float32), np.asarray(ys, np.int64), failed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=["static", "dynamic"], required=True)
    ap.add_argument("--dataset-version", default="latest")
    ap.add_argument("--dataset-dir", default=str(ROOT / "ml" / "datasets" / "local"))
    ap.add_argument("--vocabulary", default=str(ROOT / "ml" / "datasets" / "vocabulary.json"))
    ap.add_argument("--min-per-class", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    try:
        ds = load_dataset(DatasetStore(Path(a.dataset_dir)), a.dataset_version, a.kind,
                          Vocabulary(Path(a.vocabulary)), min_per_class=a.min_per_class)
    except DatasetError as exc:
        print(f"ERROR: {exc}")
        return 2
    cfg = FeatureConfig()
    X, y, failed = build_arrays(ds, np.arange(len(ds.y)), cfg, None, np.random.default_rng(0))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, X=X, y=y, signers=ds.signers, labels=np.asarray(ds.labels))
    print(f"wrote {a.out}: X{X.shape} labels={ds.labels} failed={failed}")
    for w in ds.warnings:
        print("warning:", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
