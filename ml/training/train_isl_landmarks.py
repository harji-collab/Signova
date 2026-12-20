"""Static landmark MLP for image datasets: the ISL alphabet/number set or any dataset imported
through the Training Studio (ml.datasets.isl_images.importer).

Prerequisites (one of):
    python -m ml.datasets.isl_images.importer --root "<dataset>" --name "my signs"   # any folder-per-sign set
    # or the original alphabet/number pipeline (data/isl_images):
    python -m ml.datasets.isl_images.analyze --root "<dataset>"
    python -m ml.datasets.isl_images.extract --root "<dataset>" --upscale-to 0 --min-detection 0.3
    python -m ml.datasets.isl_images.groups

Train, calibrate, evaluate, export ONNX (+ parity check + labels.json), fit the unknown-sign gate
and register the model as a CANDIDATE (deploy explicitly afterwards):
    python -m ml.training.train_isl_landmarks                                   # data/isl_images
    python -m ml.training.train_isl_landmarks --work data/image_datasets/<id>   # an imported dataset

Only signs that are usable in the Sign Dictionary (validated, strict mode) and have at least
--min-per-class complete training images are trained; the rest are listed as excluded.
Uses SIGNOVA's shared feature code (ml/preprocessing/features.py, reference="hands"), so the
live recognition engine computes exactly the same features from browser landmarks.
Progress (phase, epoch, losses, validation accuracy / precision / recall / F1) is written to
<run>/progress.json, which the API and Training Studio display.

Defaults since the external-set audit (docs/reports/isl_images/EXTERNAL_AUDIT.md):
  --augment realistic      viewpoint (yaw/pitch/roll), hand proportions, finger articulation and
                           two-hand placement variation of real landmarks (basic = first models)
  --partial-negatives on   a _NONE class learned from REAL one-hand detections of two-handed signs
                           (+ one-hand copies of two-handed training images), so an incomplete
                           two-handed sign is rejected instead of read as a one-handed sign
  --gate-fit augmented     the unknown-sign gate is fitted on the same variation the classifier
                           is trained to accept (mirror, viewpoint); the first models fitted it on
                           raw images only and rejected 99 % of mirrored test images
Live-rule numbers are produced by the real engine (decide + guard_static). External (other-source)
images are reported on their external_dev half only; the sealed half is evaluated exclusively by
`python -m ml.evaluation.external_audit --final`, which logs every evaluation.
Reproduce the first models with: --augment basic --partial-negatives off --gate-fit plain
"""
from __future__ import annotations

import argparse
import json
import re
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml.datasets.isl_images import dataset as D
from ml.datasets.isl_images.labels import WORK_DIR
from ml.datasets.isl_images.splitting import external_partition
from ml.evaluation.metrics import classification_report, expected_calibration_error
from ml.models.classifier import OnnxGestureClassifier, softmax
from ml.models.ood import MahalanobisGate
from ml.models.registry import ModelRegistry
from ml.preprocessing.preprocess import InsufficientDataError
from ml.training.trainer import Progress, fit_temperature, set_seed
from ml.vocabulary import NONE_LABEL, Vocabulary

ROOT = Path(__file__).resolve().parents[2]
DECISION = {"accept_threshold": 0.85, "min_margin": 0.20, "uncertain_threshold": 0.55}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def selective_report(probs: np.ndarray, y: np.ndarray, known: np.ndarray | None) -> dict:
    """What the live decision rule would do: accepted / uncertain / rejected rates and accepted precision."""
    top = probs.argmax(1)
    s = np.sort(probs, 1)
    p1, margin = s[:, -1], s[:, -1] - s[:, -2]
    ok = known if known is not None else np.ones(len(y), bool)
    acc = (p1 >= DECISION["accept_threshold"]) & (margin >= DECISION["min_margin"]) & ok
    unc = ~acc & (p1 >= DECISION["uncertain_threshold"]) & ok
    n = max(len(y), 1)
    return {
        "samples": int(len(y)),
        "accepted_rate": round(float(acc.mean()), 4) if len(y) else None,
        "accepted_precision": round(float((top[acc] == y[acc]).mean()), 4) if acc.any() else None,
        "uncertain_rate": round(float(unc.mean()), 4) if len(y) else None,
        "rejected_rate": round(float((~acc & ~unc).sum() / n), 4),
        "wrong_and_accepted_rate": round(float((acc & (top != y)).sum() / n), 4),
    }


def macro_prf(y: np.ndarray, pred: np.ndarray, n_classes: int) -> tuple[float, float, float]:
    from sklearn.metrics import precision_recall_fscore_support

    present = sorted(set(np.unique(y).tolist()))  # classes without validation images are not scored
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=present, average="macro", zero_division=0)
    return float(p), float(r), float(f)


def select_classes(data: D.LandmarkData, complete: np.ndarray, vocab: Vocabulary | None,
                   min_per_class: int) -> tuple[list[int], list[str]]:
    keep, excluded = [], []
    for c, g in enumerate(data.glosses):
        if vocab is not None and not vocab.is_usable(g):
            excluded.append(f"{g}: not usable in the Sign Dictionary (validate it first)")
            continue
        n = int(((data.split == "train") & complete & (data.y == c)).sum())
        if n < min_per_class:
            excluded.append(f"{g}: {n}/{min_per_class} complete training images")
            continue
        keep.append(c)
    return keep, excluded


def fit_unknown_sign_gate(mode: str, augment: str, train: tuple, val: tuple, quantile: float, seed: int,
                          cfg=D.HANDS_CONFIG) -> tuple[MahalanobisGate, str]:
    """Fit the Mahalanobis unknown-sign gate on the sign classes (never on _NONE).

    train = (X_plain, y, left, right, present) of the training sign images (aspect-corrected),
    val   = (X_plain, left, right, present) of the validation sign images.
    mode "augmented": the classifier is trained to treat mirrored / re-viewed hands as the same sign,
    so the gate is fitted on the same variation: one augmented copy per image, mirrored copies as
    their own component per class (label y*2 + mirrored). The threshold is the `quantile` of the
    validation images plus one augmented copy each. mode "plain": raw images only (first models).
    """
    Xp, y, L, R, P = train
    Xv, Lv, Rv, Pv = val
    if mode == "plain":
        return (MahalanobisGate.fit(Xp, y, Xv, quantile=quantile),
                f"fitted on {len(y)} raw training images only; threshold = {quantile} quantile of validation images")
    rng = np.random.default_rng(seed)
    aug = D.AUGMENTERS[augment]
    La, Ra, Pa, mir = aug(L, R, P, rng, return_mirror=True)
    Xg = np.concatenate([Xp, D.features_from_arrays(La, Ra, Pa, 1.0, cfg)])
    yg = np.concatenate([y * 2, y * 2 + mir.astype(np.int64)])
    Lv2, Rv2, Pv2 = aug(Lv, Rv, Pv, rng)
    gate = MahalanobisGate.fit(Xg, yg, np.concatenate([Xv, D.features_from_arrays(Lv2, Rv2, Pv2, 1.0, cfg)]),
                               quantile=quantile)
    return gate, (f"fitted on {len(y)} training images + 1 augmented copy each ({augment} profile; mirrored copies "
                  f"are separate components); threshold = {quantile} quantile of validation images + 1 augmented "
                  f"copy each")


def _min_distance(Q: np.ndarray, B: np.ndarray, exclude_self: bool = False, chunk: int = 512) -> np.ndarray:
    """Euclidean distance from every row of Q to its nearest row of B (B is Q itself if exclude_self)."""
    bb = (B * B).sum(1)
    out = np.empty(len(Q))
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk]
        d2 = (q * q).sum(1)[:, None] + bb[None, :] - 2.0 * (q @ B.T)
        if exclude_self:
            d2[np.arange(len(q)), np.arange(s, s + len(q))] = np.inf
        out[s:s + chunk] = np.sqrt(np.maximum(d2.min(1), 0.0))
    return out


class OneHandedLookalikes:
    """Finds single-hand views that are indistinguishable from a real one-handed sign.

    Reference: the one-handed training sign images that show exactly one hand, plus their mirror
    images (the classifier is trained mirror-invariant). In standardised feature space, a view is a
    lookalike of sign c when it is at least as close to an image of c as `quantile` of c's own images
    are to their nearest OTHER image of c - i.e. inside the normal spacing between examples of c.
    Teaching such a view as "not a sign" would teach the classifier to reject sign c itself
    (e.g. one hand of a two-handed sign that is exactly the one-handed number 7). Views that are merely
    similar (farther apart than examples of the same sign) stay: the classifier can separate them.
    """

    RULE = ("closer to an image (or mirror image) of a one-handed training sign than {q:.0%} of that sign's "
            "images are to their nearest other image of the same sign (standardised features)")

    def __init__(self, L: np.ndarray, R: np.ndarray, P: np.ndarray, y: np.ndarray, cfg=D.HANDS_CONFIG,
                 quantile: float = 0.95):
        one = P.sum(1) == 1
        L, R, P, y = L[one], R[one], P[one], y[one]
        self.cfg, self.quantile = cfg, quantile
        X = D.features_from_arrays(L, R, P, 1.0, cfg).astype(np.float64)
        self.mu, sd = X.mean(0), X.std(0)
        self.sd = np.where(sd > 1e-6, sd, 1.0)
        Lm, Rm, Pm = D.geometric_transform(L, R, P, mirror=True)
        Xm = self._z(D.features_from_arrays(Lm, Rm, Pm, 1.0, cfg))
        X = self._z(X)
        self.refs: list[tuple[int, float, np.ndarray]] = []   # (sign, spacing threshold, images + mirrors)
        for c in np.unique(y):
            A = X[y == c]
            if len(A) >= 2:
                tau = float(np.quantile(_min_distance(A, A, exclude_self=True), quantile))
                self.refs.append((int(c), tau, np.concatenate([A, Xm[y == c]])))

    def _z(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, np.float64) - self.mu) / self.sd

    def check(self, L: np.ndarray, R: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(is_lookalike, nearest one-handed sign or -1) for each single-hand view."""
        if len(L) == 0 or not self.refs:
            return np.zeros(len(L), bool), np.full(len(L), -1)
        Q = self._z(D.features_from_arrays(L, R, P, 1.0, self.cfg))
        ratio, near = np.full(len(Q), np.inf), np.full(len(Q), -1)
        for c, tau, B in self.refs:
            r = _min_distance(Q, B) / max(tau, 1e-9)
            better = r < ratio
            ratio[better], near[better] = r[better], c
        return ratio <= 1.0, near


def _leakage_numbers(split_info: dict) -> tuple[float | None, float | None, str]:
    lc = split_info.get("leakage_check") or {}
    if "test_near_duplicate_of_train_fraction" in lc:
        return lc["test_near_duplicate_of_train_fraction"], lc.get("random_split_baseline_fraction"), lc["definition"]
    if "block_split_fraction_test_near_identical_to_train" in lc:  # original alphabet/number pipeline
        return (lc["block_split_fraction_test_near_identical_to_train"],
                lc.get("random_split_fraction_test_near_identical_to_train"), lc.get("threshold_definition", ""))
    return None, None, ""


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(WORK_DIR), help="dataset work dir (index.npz, landmarks.npz, split.npz)")
    ap.add_argument("--dataset-id", default=None, help="imported dataset id (recorded in the model metadata)")
    ap.add_argument("--models-dir", default=str(ROOT / "ml" / "models"))
    ap.add_argument("--vocabulary", default=str(ROOT / "ml" / "datasets" / "vocabulary.json"),
                    help="Sign Dictionary file; only usable signs are trained ('' = no filter)")
    ap.add_argument("--allow-unvalidated", action="store_true",
                    help="development only: also train signs that are not validated")
    ap.add_argument("--min-per-class", type=int, default=10, help="min complete training images per sign")
    ap.add_argument("--hidden", default="256,128,64")
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10, help="early stopping: epochs without val-loss improvement")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aug-copies", type=int, default=2, help="augmented copies per training image per epoch")
    ap.add_argument("--ood-quantile", type=float, default=0.95,
                    help="validation quantile for the unknown-sign gate (0.95 chosen on validation + train partials)")
    ap.add_argument("--augment", choices=sorted(D.AUGMENTERS), default="realistic",
                    help="landmark augmentation profile (basic = the first models)")
    ap.add_argument("--partial-negatives", choices=["on", "off"], default="on",
                    help="learn a _NONE class from real one-hand detections of two-handed signs")
    ap.add_argument("--gate-fit", choices=["augmented", "plain"], default="augmented",
                    help="fit the unknown-sign gate on augmented training features (consistent with the "
                         "classifier) or on raw training images only (the first models)")
    ap.add_argument("--samples-dir", default=str(ROOT / "ml" / "datasets" / "local"),
                    help="recorded Training Studio samples: evaluated as a signer-independent test when they "
                         "include trained signs ('' = skip)")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--no-register", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    work = Path(a.work)
    legacy = work.resolve() == WORK_DIR.resolve()
    registry = ModelRegistry(Path(a.models_dir))
    m = re.match(r"^static-v(\d{3,})-", a.model_id or "")
    version = int(m.group(1)) if m else registry.next_version("static")
    ts = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    model_id = a.model_id or (f"static-v{version:03d}-isl-alnum-mlp-{ts}" if legacy else f"static-v{version:03d}-img-{ts}")
    run = registry.run_dir(model_id)
    if (run / "model.onnx").exists():
        print(f"error: {run} already contains a trained model")
        return 1
    run.mkdir(parents=True, exist_ok=True)
    prog = Progress(run / "progress.json", a.epochs)
    try:
        return _train(a, work, legacy, registry, model_id, version, run, prog)
    except InsufficientDataError as exc:
        prog.update(phase="failed", message=str(exc))
        return 2
    except Exception as exc:  # report every failure honestly
        traceback.print_exc()
        prog.update(phase="failed", message=f"{type(exc).__name__}: {exc}")
        return 1


def _train(a, work: Path, legacy: bool, registry: ModelRegistry, model_id: str, version: int, run: Path,
           prog: Progress) -> int:
    import torch
    from torch import nn

    from ml.evaluation.external_audit import (live_decisions, live_summary, recorded_samples_eval,
                                             robustness_check)
    from ml.training.export_onnx import export
    from ml.training.models import build_model

    t_start = time.time()
    set_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "cuda" if a.device in ("auto", "cuda") and torch.cuda.is_available() else "cpu"
    if a.device == "cuda" and device == "cpu":
        print("WARNING: CUDA requested but not available; training on CPU", flush=True)
    prog.update(phase="loading", message=f"loading landmarks from {work}")
    if not (work / "split.npz").exists():
        raise InsufficientDataError(f"{work} is not a finished image import (split.npz missing)")
    data = D.load(work)
    split_info = json.loads((work / "split.json").read_text(encoding="utf-8"))
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8")) if (work / "manifest.json").exists() else {}
    dataset_id = a.dataset_id or manifest.get("id") or ("isl-alnum" if legacy else work.name)
    vocab = Vocabulary(Path(a.vocabulary), strict=not a.allow_unvalidated) if a.vocabulary else None

    keep, excluded = select_classes(data, D.complete_mask(data, D.hand_profile(data, data.split == "train")),
                                    vocab, a.min_per_class)
    if len([c for c in keep if data.glosses[c] != NONE_LABEL]) < 2:
        raise InsufficientDataError("need at least 2 usable signs with enough complete training images; "
                                    "excluded: " + "; ".join(excluded))
    data = D.subset_classes(data, keep)
    cfg = D.HANDS_CONFIG
    augmenter = D.AUGMENTERS[a.augment]
    profile = D.hand_profile(data, data.split == "train")
    complete = D.complete_mask(data, profile)
    partial_rows = (data.n_hands > 0) & ~complete      # one hand of a two-handed sign detected
    glosses = list(data.glosses)
    two_handed = [c for c, g in enumerate(glosses) if profile[g]["hands"] == "two" and g != NONE_LABEL]
    use_neg = a.partial_negatives == "on" and bool(two_handed)
    if use_neg and NONE_LABEL not in glosses:
        glosses.append(NONE_LABEL)                      # appended last: dataset label indices stay valid
        profile[NONE_LABEL] = {"two_hand_rate": 0.0, "hands": "one"}
    none_idx = glosses.index(NONE_LABEL) if NONE_LABEL in glosses else -1
    n_classes = len(glosses)
    names = np.array(glosses)

    def idx(split: str, require_complete: bool = True) -> np.ndarray:
        m = data.split == split
        return np.flatnonzero(m & complete) if require_complete else np.flatnonzero(m)

    tr, va, te = idx("train"), idx("val"), idx("test")
    ext_part = external_partition(data.rel, data.y, data.split)
    ext_dev, ext_sealed = np.flatnonzero(ext_part == "external_dev"), np.flatnonzero(ext_part == "external_sealed")
    if len(va) == 0 or len(te) == 0:
        raise InsufficientDataError("validation or test split is empty; import more images per sign")

    def feats(i: np.ndarray) -> np.ndarray:
        L, R = D.aspect_corrected(data, i)
        return D.features_from_arrays(L, R, data.present[i], 1.0, cfg)

    def feats_arr(L: np.ndarray, R: np.ndarray, P: np.ndarray) -> np.ndarray:
        return D.features_from_arrays(L, R, P, 1.0, cfg)

    # ---- training set: complete sign images (+ _NONE = incomplete two-handed signs) ----------------
    Ltr, Rtr = D.aspect_corrected(data, tr)
    Ptr, ytr = data.present[tr], data.y[tr]
    negatives: dict = {"enabled": use_neg}
    lookalike = None
    if use_neg:
        one_handed = np.array([profile[g]["hands"] == "one" and g != NONE_LABEL for g in data.glosses])
        ref = tr[one_handed[data.y[tr]]]
        Lr, Rr = D.aspect_corrected(data, ref)
        lookalike = OneHandedLookalikes(Lr, Rr, data.present[ref], data.y[ref], cfg)
        ptr = np.flatnonzero((data.split == "train") & partial_rows)
        Lp, Rp = D.aspect_corrected(data, ptr)
        counts = np.bincount(ytr, minlength=len(data.glosses))
        per_sign = max(50, int(np.median(counts[counts > 0])) // 8)
        Ld, Rd, Pd = [np.zeros((0, 21, 3), np.float32)] * 2 + [np.zeros((0, 2), bool)]
        src = [data.y[ptr]]
        for c in two_handed:
            rows = tr[(ytr == c) & data.present[tr].all(1)]
            if len(rows) == 0:
                continue
            rows = rng.choice(rows, size=min(per_sign, len(rows)), replace=False)
            L2, R2 = D.aspect_corrected(data, rows)
            l, r, p, _ = D.drop_one_hand(L2, R2, data.present[rows], rng)
            Ld, Rd, Pd = np.concatenate([Ld, l]), np.concatenate([Rd, r]), np.concatenate([Pd, p])
            src.append(np.full(len(l), c))
        Ln, Rn = np.concatenate([Lp, Ld]), np.concatenate([Rp, Rd])
        Pn, src = np.concatenate([data.present[ptr], Pd]), np.concatenate(src)
        # A single hand that IS a one-handed sign must never be taught as "not a sign": that sign would
        # become unrecognisable. Such views are ambiguous and are left out of _NONE.
        amb, near = lookalike.check(Ln, Rn, Pn)
        real = np.arange(len(Ln)) < len(ptr)
        Ltr, Rtr = np.concatenate([Ltr, Ln[~amb]]), np.concatenate([Rtr, Rn[~amb]])
        Ptr = np.concatenate([Ptr, Pn[~amb]])
        ytr = np.concatenate([ytr, np.full(int((~amb).sum()), none_idx)])
        pairs: dict[str, int] = {}
        for s, n in zip(src[amb], near[amb]):
            key = f"{glosses[s]} (one hand) ~ {glosses[n]}"
            pairs[key] = pairs.get(key, 0) + 1
        negatives.update({
            "label": NONE_LABEL, "real_one_hand_detections": int((real & ~amb).sum()),
            "one_hand_copies": int((~real & ~amb).sum()), "one_hand_copies_per_sign": per_sign,
            "left_out_as_one_handed_lookalikes": {
                "real": int((real & amb).sum()), "copies": int((~real & amb).sum()),
                "rule": OneHandedLookalikes.RULE.format(q=lookalike.quantile),
                "pairs": dict(sorted(pairs.items(), key=lambda kv: -kv[1]))},
            "from_signs": [glosses[c] for c in two_handed],
            "meaning": "an incomplete view of a two-handed sign (one hand missing): rejected as unknown",
            "validation": "real one-hand detections in the validation split", "test": "real one-hand detections in the test split"})
    is_sign_tr = ytr != none_idx
    Xtr_plain = feats_arr(Ltr, Rtr, Ptr)

    # ---- validation: complete sign images + REAL one-hand detections as _NONE (no synthetic data) --
    pva = np.flatnonzero((data.split == "val") & partial_rows) if use_neg else np.zeros(0, np.int64)
    if lookalike is not None and len(pva):
        Lv_, Rv_ = D.aspect_corrected(data, pva)
        amb_v, _ = lookalike.check(Lv_, Rv_, data.present[pva])
        negatives["left_out_as_one_handed_lookalikes"]["validation"] = int(amb_v.sum())
        pva = pva[~amb_v]
    Xva = feats(np.concatenate([va, pva]))
    yva = np.concatenate([data.y[va], np.full(len(pva), none_idx)])
    sign_va = np.arange(len(yva)) < len(va)
    Xte, yte = feats(te), data.y[te]
    print(f"device={device}  classes={n_classes}  train={len(tr)} (+{int((~is_sign_tr).sum())} _NONE) "
          f"val={len(va)} (+{len(pva)} _NONE) test(complete)={len(te)}  external_dev={len(ext_dev)} "
          f"(sealed {len(ext_sealed)} not used)  augment={a.augment}  gate={a.gate_fit}  excluded={excluded}", flush=True)

    hidden = tuple(int(h) for h in a.hidden.split(","))
    arch = {"hidden": list(hidden), "dropout": a.dropout, "norm": "batch", "act": "relu"}
    model = build_model("static", cfg.static_dim, n_classes, arch)
    model.norm.fit(torch.from_numpy(Xtr_plain))
    model.to(device)
    counts = np.bincount(ytr, minlength=n_classes).astype(np.float32)
    weights = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    Xva_t, yva_t = torch.from_numpy(Xva).to(device), torch.from_numpy(yva).to(device)
    g = torch.Generator().manual_seed(a.seed)
    best, best_acc, best_state, wait, history = float("inf"), 0.0, None, 0, []
    prog.update(phase="training", message=f"{n_classes} classes, {len(Ltr)} training / {len(yva)} validation examples "
                                          f"on {device} ({split_info.get('strategy', 'frame_blocks')} split, "
                                          f"{a.augment} augmentation)")
    for epoch in range(1, a.epochs + 1):
        # fresh augmentation every epoch: originals + `aug_copies` augmented copies
        parts, labels = [Xtr_plain], [ytr]
        for _ in range(a.aug_copies):
            L2, R2, P2 = augmenter(Ltr, Rtr, Ptr, rng)
            parts.append(feats_arr(L2, R2, P2))
            labels.append(ytr)
        X = torch.from_numpy(np.concatenate(parts)).to(device)
        Y = torch.from_numpy(np.concatenate(labels)).to(device)
        model.train()
        perm = torch.randperm(len(Y), generator=g).to(device)
        tot, correct = 0.0, 0
        for s in range(0, len(perm), a.batch_size):
            b = perm[s:s + a.batch_size]
            if len(b) < 2:
                continue  # BatchNorm needs >1 sample
            opt.zero_grad()
            out = model(X[b])
            loss = loss_fn(out, Y[b])
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
            correct += int((out.argmax(1) == Y[b]).sum())
        sched.step()
        model.eval()
        with torch.no_grad():
            vo = model(Xva_t)
            vloss = float(nn.functional.cross_entropy(vo, yva_t))
            vpred = vo.argmax(1).cpu().numpy()
        # accuracy / P / R / F1 over the sign images (a _NONE prediction for a sign counts as a miss)
        vacc = float((vpred[sign_va] == yva[sign_va]).mean())
        vp, vr, vf = macro_prf(yva[sign_va], vpred[sign_va], n_classes)
        rec = {"epoch": epoch, "train_loss": round(tot / len(Y), 5), "val_loss": round(vloss, 5),
               "train_accuracy": round(correct / len(Y), 4), "val_accuracy": round(vacc, 4),
               "val_macro_precision": round(vp, 4), "val_macro_recall": round(vr, 4), "val_macro_f1": round(vf, 4)}
        if len(pva):
            rec["val_none_recall"] = round(float((vpred[~sign_va] == none_idx).mean()), 4)
        history.append(rec)
        if vloss < best - 1e-4:
            best, best_acc, wait = vloss, vacc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        prog.update(epoch=epoch, history=history, best_val_accuracy=round(best_acc, 4),
                    message=f"epoch {epoch}: train_loss {rec['train_loss']:.4f} train_acc {rec['train_accuracy']:.4f} "
                            f"val_loss {vloss:.4f} val_acc {vacc:.4f} val_f1 {vf:.4f}")
        if wait >= a.patience:
            prog.update(message=f"early stopping at epoch {epoch} (no val-loss improvement for {a.patience} epochs)")
            break
    model.load_state_dict(best_state)  # type: ignore[arg-type]
    model.cpu().eval()

    def logits_of(X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(X)).numpy()

    # ---- calibration + unknown-sign gate (validation only) -----------------------------------------
    prog.update(phase="calibrating", message="temperature scaling + unknown-sign gate on the validation split")
    lv, lt = logits_of(Xva), logits_of(Xte)
    T = fit_temperature(lv, yva)
    gsel = np.flatnonzero(is_sign_tr)
    vsel = np.flatnonzero(sign_va & (yva != none_idx))
    Lv, Rv = D.aspect_corrected(data, va[vsel])
    gate, gate_desc = fit_unknown_sign_gate(
        a.gate_fit, a.augment, (Xtr_plain[gsel], ytr[gsel], Ltr[gsel], Rtr[gsel], Ptr[gsel]),
        (Xva[vsel], Lv, Rv, data.present[va[vsel]]), a.ood_quantile, a.seed + 1, cfg)
    prog.update(phase="evaluating", message=f"temperature={T}; evaluating on {len(yte)} held-out test images")
    pt = softmax(lt, T)
    report = classification_report(yte, pt.argmax(1), glosses)
    m = report["metrics"]
    m["ece_uncalibrated"] = round(expected_calibration_error(softmax(lt, 1.0), yte), 4)
    m["ece_calibrated"] = round(expected_calibration_error(pt, yte), 4)
    m["temperature"] = T
    m["best_val_loss"] = round(best, 5)
    m["best_val_accuracy"] = round(best_acc, 4)
    if none_idx >= 0:
        m["test_predicted_none_rate"] = round(float((pt.argmax(1) == none_idx).mean()), 4)

    # end-to-end on ALL test images: no detection = error; incomplete detection classified as-is
    te_all = idx("test", require_complete=False)
    det = data.n_hands[te_all] > 0
    pred_all = np.full(len(te_all), -1)
    if det.any():
        pred_all[det] = logits_of(feats(te_all[det])).argmax(1)
    m["end_to_end_accuracy"] = round(float((pred_all == data.y[te_all]).mean()), 4)

    # ---- export (ONNX + class-label mapping), latency, register ---------------------------------
    prog.update(phase="exporting", message="exporting ONNX + labels.json and checking parity")
    torch.save(model.state_dict(), run / "model.pt")
    english = {}
    if a.vocabulary:
        v_all = Vocabulary(Path(a.vocabulary), strict=False)
        english = {gl: (v_all.get(gl).english if v_all.get(gl) else None) for gl in glosses}
    folders: dict[str, list[str]] = {}
    if (work / "import_report.json").exists():
        rep = json.loads((work / "import_report.json").read_text(encoding="utf-8"))
        for c in rep.get("classes", []):
            if c.get("gloss"):
                folders.setdefault(c["gloss"], []).append(c["folder"])

    def class_row(i: int, gl: str) -> dict:
        row = {"index": i, "gloss": gl, "english": english.get(gl), "source_folders": folders.get(gl, []),
               "hands": profile[gl]["hands"]}
        if gl == NONE_LABEL and use_neg:
            row["learned_from"] = "one-hand detections of two-handed signs (never emitted: rejected as unknown)"
        return row

    label_map = {
        "model_id": model_id, "format": "signova-labels/1",
        "labels": glosses,
        "classes": [class_row(i, gl) for i, gl in enumerate(glosses)],
        "input": {"name": "features", "dtype": "float32", "shape": ["batch", cfg.static_dim],
                  "feature_config": cfg.to_dict(), "feature_fingerprint": cfg.fingerprint(),
                  "computed_by": "ml.preprocessing.features.static_features (hands-only reference)"},
        "output": {"name": "logits", "shape": ["batch", n_classes],
                   "probabilities": f"softmax(logits / temperature), temperature={T}"},
        "temperature": T,
        "unknown_sign_rejection": {**DECISION, "ood_gate": "ood.npz (Mahalanobis, Ledoit-Wolf)",
                                   "ood_threshold": round(gate.threshold, 4), "ood_quantile": a.ood_quantile,
                                   "ood_gate_fit": gate_desc,
                                   "none_class": negatives if use_neg else None,
                                   "two_handed_signs_need_two_hands": sorted(g for g, v in profile.items()
                                                                            if v["hands"] == "two")},
    }
    onnx_info = export(model, "static", cfg, run / "model.onnx",
                       metadata={"signova_model_id": model_id, "signova_labels": json.dumps(glosses),
                                 "signova_feature_fingerprint": cfg.fingerprint(), "signova_temperature": str(T)})
    (run / "labels.json").write_text(json.dumps(label_map, indent=1), encoding="utf-8")
    gate.save(run / "ood.npz")
    lk, lk_rand, lk_def = _leakage_numbers(split_info)
    signer_independent = bool(split_info.get("signer_independent", False))
    if legacy:
        dataset_version = "isl-images:" + str(np.load(work / "landmarks.npz")["settings_key"])
        source = "user-supplied ISL alphabet/number image dataset (35 classes, folder labels)"
    else:
        dataset_version = f"images:{dataset_id}"
        source = f"imported image dataset '{manifest.get('name', dataset_id)}' ({manifest.get('root', work)})"
    meta = {
        "model_id": model_id, "kind": "static", "version": version, "labels": glosses,
        "feature_config": cfg.to_dict(), "feature_fingerprint": cfg.fingerprint(), "temperature": T,
        "arch": arch, "architecture": "StaticMLP", "parameters": int(sum(p.numel() for p in model.parameters())),
        "dataset_version": dataset_version, "dataset": {
            "source": source, "dataset_id": dataset_id, "work_dir": str(work), "classes": glosses,
            "excluded_classes": excluded, "hand_profile": profile, "split_method": split_info.get("method"),
            "split_strategy": split_info.get("strategy", "frame_blocks"), "signer_independent": signer_independent},
        "seed": a.seed, "params": {k: v for k, v in vars(a).items() if k not in ("work", "models_dir", "vocabulary")},
        "device": device, "onnx": onnx_info, "ood": {"method": "Mahalanobis (Ledoit-Wolf)", "quantile": a.ood_quantile,
                                                     "threshold": round(gate.threshold, 4), "fit": gate_desc},
        "augmentation": {"profile": a.augment, "copies_per_epoch": a.aug_copies,
                         "parameters": D.REALISTIC if a.augment == "realistic" else
                         {"rotate_deg": 15.0, "x_scale": 0.10, "noise": 0.012, "mirror_p": 0.5}},
        "label_map": "labels.json",
        "input_requirements": "SIGNOVA landmark frames (MediaPipe hands); pose/face not required. Send the camera "
                              "aspect ratio (width/height) for correct geometry.",
        "created_at": _now(), "torch_version": torch.__version__,
    }
    (run / "metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    clf = OnnxGestureClassifier(run)
    latency = clf.benchmark(runs=500)
    robustness = robustness_check(clf, data, te, yte)

    # ---- the live decision rule, run by the real engine (decide + guard_static) ------------------
    prog.update(phase="evaluating", message="live decision rule (recognition engine) on test, one-hand and external images")
    live = live_summary(live_decisions(clf, data, te), list(names[yte]))
    gate_obj, clf.ood = clf.ood, None
    live_no_gate = live_summary(live_decisions(clf, data, te), list(names[yte]))
    clf.ood = gate_obj
    part_te = np.flatnonzero((data.split == "test") & partial_rows)
    partial = {"samples": int(len(part_te)),
               "definition": "real test images where MediaPipe found only one hand of a two-handed sign; "
                             "the right outcome is a rejection"}
    if len(part_te):
        partial.update(live_summary(live_decisions(clf, data, part_te), list(names[data.y[part_te]])))
        pp = logits_of(feats(part_te)).argmax(1)
        pairs: dict[str, int] = {}
        for t, p in zip(names[data.y[part_te]], names[pp]):
            pairs[f"{t} -> {p}"] = pairs.get(f"{t} -> {p}", 0) + 1
        partial["top_predictions"] = dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:8])

    # ---- other-source images: the external_dev half only (the sealed half stays untouched) --------
    external: dict = {"images": int(len(ext_dev)), "subset": "external_dev",
                      "sealed_half": {"images": int(len(ext_sealed)), "evaluated": False,
                                      "how": "python -m ml.evaluation.external_audit --final (logged)"}}
    convention_flags = []
    ext_det = ext_dev[data.n_hands[ext_dev] > 0]
    external["hands_detected"] = int(len(ext_det))
    if len(ext_det):
        pe = softmax(logits_of(feats(ext_det)), T)
        ye, pred_e = data.y[ext_det], pe.argmax(1)
        external["accuracy_on_detected"] = round(float((pred_e == ye).mean()), 4)
        external["end_to_end_accuracy"] = round(float((pred_e == ye).sum() / len(ext_dev)), 4)
        per = {}
        for c in np.unique(data.y[ext_dev]):
            mk = ye == c
            cnt = np.bincount(pred_e[mk], minlength=n_classes)
            per[glosses[c]] = {"images": int((data.y[ext_dev] == c).sum()), "detected": int(mk.sum()),
                               "accuracy_on_detected": round(float((pred_e[mk] == c).mean()), 4) if mk.any() else None,
                               "predicted_as": {glosses[j]: int(cnt[j]) for j in np.argsort(-cnt)[:3] if cnt[j]}}
            top = int(np.argmax(cnt))
            if mk.sum() >= 10 and top != c and cnt[top] / mk.sum() >= 0.8:
                convention_flags.append({"external_class": glosses[c], "predicted_as": glosses[top],
                                         "share": round(float(cnt[top] / mk.sum()), 4)})
        external["per_class"] = per
        external["live_decision_rule"] = live_summary(live_decisions(clf, data, ext_det), list(names[ye]))
        external["possible_convention_conflicts"] = convention_flags
    recorded = recorded_samples_eval(clf, Path(a.samples_dir)) if a.samples_dir else None

    one = D.features_from_arrays(Ltr[:1], Rtr[:1], Ptr[:1], 1.0, cfg)
    t0 = time.perf_counter()
    for _ in range(500):
        D.features_from_arrays(Ltr[:1], Rtr[:1], Ptr[:1], 1.0, cfg)
    feat_ms = (time.perf_counter() - t0) * 2
    gpu_latency = None
    if torch.cuda.is_available():
        gm = model.to("cuda").eval()
        xb = torch.from_numpy(one).cuda()
        with torch.no_grad():
            for _ in range(50):
                gm(xb)
            torch.cuda.synchronize()
            times = []
            for _ in range(500):
                t0 = time.perf_counter()
                gm(xb)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000)
        gpu_latency = {"mean": round(float(np.mean(times)), 4), "p95": round(float(np.percentile(times, 95)), 4),
                       "device": torch.cuda.get_device_name(0), "runtime": "PyTorch CUDA, batch 1"}
        model.cpu()
    warnings = []
    if not signer_independent:
        warnings.append("NOT signer-independent: " + (split_info.get("signer_note") or
                        "the dataset has no signer metadata and the main source appears to be a single "
                        "signer/background per class. Test accuracy measures unseen frames of the same recordings."))
    if lk is not None:
        warnings.append(f"Leakage-controlled split: {lk:.1%} of test images are still near-identical to a training "
                        f"image ({lk_def}); a random split would give "
                        + (f"{lk_rand:.1%}." if lk_rand is not None else "a higher value."))
    if use_neg and NONE_LABEL not in data.glosses:  # _NONE was added from one-hand detections only
        warnings.append("_NONE here only covers incomplete two-handed signs (one hand missing). Arbitrary "
                        "non-sign hand shapes are rejected by the calibrated thresholds and the unknown-sign gate; "
                        "import a _NONE folder or record _NONE samples to learn them too.")
    elif NONE_LABEL not in glosses:
        warnings.append("No '_NONE' (non-sign) class in the data; unknown-gesture rejection relies on calibrated "
                        "thresholds and the Mahalanobis gate. Record or import _NONE samples to strengthen it.")
    for f in convention_flags:
        warnings.append(f"External {f['external_class']} images are predicted as {f['predicted_as']} in "
                        f"{f['share']:.0%} of cases: they probably use a different sign convention than the training "
                        f"images. Check them with `python -m ml.evaluation.external_audit` before trusting the "
                        f"external metric.")
    if recorded is None or not recorded.get("sign_samples"):
        warnings.append("No recorded samples of these signs from another signer: real-world (new person, webcam) "
                        "accuracy is unmeasured. Record a few per sign in the Training Studio and run "
                        "`python -m ml.evaluation.external_audit --recorded`.")
    moving = [gl for gl in ("FS_J", "FS_Z") if gl in glosses]
    if moving:
        warnings.append(f"{', '.join(moving)}: usually signed with motion in ISL; this dataset only contains still images.")
    if T == 1.0 and best_acc >= 0.999:
        warnings.append("Temperature not identifiable: the validation split is classified perfectly, so "
                        "probabilities are left uncalibrated (T=1) instead of being sharpened.")
    missing_test = [gl for c, gl in enumerate(glosses) if gl != NONE_LABEL and not (yte == c).any()]
    if missing_test:
        warnings.append(f"No test images for {', '.join(missing_test)}: their precision/recall are not measured.")
    if excluded:
        warnings.append(f"{len(excluded)} sign(s) excluded from training: " + "; ".join(excluded))
    if len(yte) < 5 * n_classes:
        warnings.append(f"Small test set ({len(yte)} images for {n_classes} signs): metrics have high variance.")
    evaluation = {
        "model_id": model_id, "kind": "static", "dataset_version": dataset_version, "generated_at": _now(),
        "split": {"method": split_info.get("method"), "strategy": split_info.get("strategy", "frame_blocks"),
                  "counts": split_info.get("counts"), "signer_independent": signer_independent,
                  "signers": split_info.get("signers"), "leakage_check": split_info.get("leakage_check"),
                  "test_complete_detections": int(len(te)), "test_all_images": int(len(te_all))},
        "metrics": m, "per_class": report["per_class"], "confusion_matrix": report["confusion_matrix"],
        "model_size_bytes": onnx_info["size_bytes"], "latency_ms": latency,
        "feature_extraction_ms_per_frame": round(feat_ms, 4), "gpu_latency_ms": gpu_latency,
        "live_decision_rule": {"with_ood_gate": live, "without_ood_gate": live_no_gate, "rule": DECISION,
                               "engine": "backend.app.services.recognition.engine.predict_once (decide + guard_static)"},
        "robustness": robustness, "external_domain_shift": external, "incomplete_two_hand_detections": partial,
        "recorded_signers": recorded, "unknown_sign_rejection": {"none_class": negatives, "ood_gate": gate_desc},
        "augmentation": meta["augmentation"],
        "excluded_classes": excluded, "comparison": None, "warnings": warnings, "training_history": history,
        "training_seconds": round(time.time() - t_start, 1), "device": device,
    }
    (run / "evaluation.json").write_text(json.dumps(evaluation, indent=1), encoding="utf-8")
    print(json.dumps({"model_id": model_id, "metrics": m, "live_with_gate": live, "partial": partial,
                      "robustness": robustness,
                      "external_dev": {k: v for k, v in external.items() if k != "per_class"},
                      "latency_ms": latency, "gpu": gpu_latency}, indent=1), flush=True)
    if a.no_register:
        prog.update(phase="done", message=f"finished (not registered): test accuracy {m['accuracy']}")
        return 0
    registry.register(model_id, "static", version, {
        "dataset_version": dataset_version, "labels": glosses, "feature_fingerprint": cfg.fingerprint(),
        "onnx_size_bytes": onnx_info["size_bytes"], "latency_ms_mean": latency["mean"], "temperature": T,
        "source": "images", "image_dataset": dataset_id,
        "metrics": {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "macro_precision": m["macro_precision"],
                    "macro_recall": m["macro_recall"], "signer_independent": signer_independent,
                    "test_samples": m["test_samples"]}})
    prog.update(phase="done", message=f"registered candidate {model_id}: test accuracy {m['accuracy']}, "
                                      f"macro-F1 {m['macro_f1']}. Review, then deploy explicitly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
