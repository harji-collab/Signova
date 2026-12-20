"""Root-cause audit of a static image-trained sign classifier on other-source ("external") images.

    python -m ml.evaluation.external_audit --work data/image_datasets/<id> --model-id <model id>
    python -m ml.evaluation.external_audit --work data/image_datasets/<id> --final --model-id A --model-id B

The default audit uses only the external_dev half (see ml.datasets.isl_images.splitting.
external_partition). It writes <run>/audit/external_audit.json plus a confusion-matrix PNG and a
failure gallery, and checks:

  1 label mapping   folder -> gloss -> dataset index -> model output index; labels.json, ONNX
                    metadata and the registry agree
  2 feature parity  the training/evaluation feature path, the live engine path (static_features
                    over an 8-frame hold with the camera aspect) and the hand-slot assignment give
                    identical features; ONNX and PyTorch give the same probabilities
  3 live rule       the real engine decision (decide + guard_static via predict_once) on test,
                    partial-hand and external images
  4 confusion       external confusion matrix, label-permutation test (Hungarian), model-free
                    nearest-neighbour check, rank of the true class by distance
  5 domain shift    handedness label, palm orientation, in-plane roll angle, hand size in image,
                    number of hands, out-of-distribution score; train vs external per class
  6 diagnostics     predictions with mirrored or rotated external landmarks, to test whether a
                    handedness or orientation mismatch explains the errors (never used for training)
  7 leakage/signers split leakage numbers and signer metadata from the import

--final evaluates the external_sealed half once per call for the given models and appends the
result to <work>/sealed_evaluations.json, so every look at the final test set is on record.
Nothing here is simulated: all numbers come from stored MediaPipe landmarks, the exported ONNX
model and the dataset images.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml.datasets.isl_images import dataset as D
from ml.datasets.isl_images.splitting import external_partition
from ml.models.classifier import OnnxGestureClassifier, softmax
from ml.preprocessing.features import static_features
from ml.preprocessing.landmarks import PRESENT_LEFT, PRESENT_RIGHT, LandmarkSequence

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "ml" / "models" / "runs"
NORMAL = slice(64, 67)       # slot-0 palm normal inside the 159-dim hands features (1 + 60 + 3)
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _r(x, n=4):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# ---------------------------------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------------------------------
def features(data: D.LandmarkData, idx: np.ndarray, cfg=D.HANDS_CONFIG) -> np.ndarray:
    """Exactly the training / evaluation feature path of ml.training.train_isl_landmarks."""
    L, R = D.aspect_corrected(data, idx)
    return D.features_from_arrays(L, R, data.present[idx], 1.0, cfg)


def hold_sequence(left: np.ndarray, right: np.ndarray, present: np.ndarray, aspect: float, frames: int = 8
                  ) -> LandmarkSequence:
    """A still image as the live engine sees a held sign: `frames` identical raw browser frames."""
    seq = LandmarkSequence.empty(frames)
    seq.left_hand[:], seq.right_hand[:] = left, right
    seq.present[:, PRESENT_LEFT], seq.present[:, PRESENT_RIGHT] = present[0], present[1]
    seq.meta["aspect"] = float(aspect)
    return seq


def live_decisions(clf, data: D.LandmarkData, idx: np.ndarray) -> list:
    """The real engine decision (decide + guard_static) for each image, via predict_once."""
    from backend.app.services.recognition.engine import EngineConfig, predict_once

    cfg = EngineConfig()
    out = []
    for i in idx:
        seq = hold_sequence(data.left[i], data.right[i], data.present[i], data.aspect[i])
        out.append(predict_once(seq, "static", clf, None, cfg, lambda g: True, camera_aspect=float(data.aspect[i])))
    return out


def live_summary(decisions: list, truth: list[str]) -> dict:
    n = max(len(decisions), 1)
    acc = np.array([d.status == "accepted" for d in decisions])
    unc = np.array([d.status == "uncertain" for d in decisions])
    right = np.array([d.gloss == t for d, t in zip(decisions, truth)])
    reasons: dict[str, int] = {}
    for d in decisions:
        if d.status not in ("accepted", "uncertain"):
            key = d.reason.split(" (")[0] if "distance" in d.reason else d.reason
            key = "two-handed sign seen with one hand" if "two-handed sign" in key else key
            key = "confidence below threshold" if key.startswith("confidence") else key
            reasons[key] = reasons.get(key, 0) + 1
    return {
        "samples": len(decisions),
        "accepted_rate": _r(acc.mean()) if len(decisions) else None,
        "accepted_precision": _r(right[acc].mean()) if acc.any() else None,
        "uncertain_rate": _r(unc.mean()) if len(decisions) else None,
        "rejected_rate": _r((~acc & ~unc).sum() / n),
        "wrong_and_accepted_rate": _r((acc & ~right).sum() / n),
        "rejection_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
    }


def _mahalanobis_all(gate, X: np.ndarray) -> np.ndarray:
    """Distance of every sample to every class centroid in the gate's space: (N, C)."""
    Z = (np.asarray(X, np.float32) - gate.mean) / gate.std
    out = np.empty((len(Z), len(gate.centroids)), np.float32)
    for s in range(0, len(Z), 2048):
        d = Z[s:s + 2048, None, :] - gate.centroids[None, :, :]
        out[s:s + 2048] = np.sqrt(np.maximum(np.einsum("bcd,de,bce->bc", d, gate.precision, d, optimize=True), 0))
    return out


def _geometry(data: D.LandmarkData, idx: np.ndarray, X: np.ndarray) -> dict[str, np.ndarray]:
    """Per image: slot-0 (image-left / only) hand roll angle, size in the image, palm-normal z."""
    L, R = D.aspect_corrected(data, idx)
    P = data.present[idx]
    first_r = P[:, 1] & (~P[:, 0] | (R[:, 0, 0] <= L[:, 0, 0]))
    H = np.where(first_r[:, None, None], R, L)
    v = H[:, 9, :2] - H[:, 0, :2]
    roll = np.degrees(np.arctan2(-v[:, 1], v[:, 0]))          # 90 = fingers pointing straight up
    asp = data.aspect[idx]
    ext = np.maximum((H[:, :, 0].max(1) - H[:, :, 0].min(1)) / asp, H[:, :, 1].max(1) - H[:, :, 1].min(1))
    return {"roll_deg": roll, "hand_extent": ext, "palm_normal_z": X[:, NORMAL][:, 2]}


def _stats(v: np.ndarray) -> dict:
    if len(v) == 0:
        return {}
    q = np.percentile(v, [10, 50, 90])
    return {"p10": _r(q[0], 2), "median": _r(q[1], 2), "p90": _r(q[2], 2)}


def _transform(data: D.LandmarkData, idx: np.ndarray, mirror: bool = False, rotate_deg: float = 0.0):
    """Mirrored and / or in-plane rotated copies of real landmarks (diagnostic only)."""
    L, R = D.aspect_corrected(data, idx)
    return D.features_from_arrays(*D.geometric_transform(L, R, data.present[idx], mirror=mirror, roll_deg=rotate_deg),
                                  1.0, D.HANDS_CONFIG)


VIEWPOINTS = (("as_captured", {}), ("mirrored", {"mirror": True}), ("roll_-15deg", {"roll_deg": -15}),
              ("roll_+15deg", {"roll_deg": 15}), ("roll_-30deg", {"roll_deg": -30}), ("roll_+30deg", {"roll_deg": 30}),
              ("yaw_-30deg", {"yaw_deg": -30}), ("yaw_+30deg", {"yaw_deg": 30}))


def robustness_check(clf, data: D.LandmarkData, idx: np.ndarray, y_model: np.ndarray) -> dict:
    """Classifier accuracy and unknown-sign-gate acceptance on REAL test landmarks seen mirrored (other
    hand / mirrored camera) or from another viewpoint. A stress test of invariance, not a real-world
    accuracy: the transformed hands are the same recordings."""
    L, R = D.aspect_corrected(data, idx)
    P = data.present[idx]
    out: dict = {"definition": "accuracy and gate acceptance on the real test landmarks after a deterministic "
                               "viewpoint change (mirror = the other hand or a mirrored camera)",
                 "images": int(len(idx))}
    for name, kw in VIEWPOINTS:
        X = D.features_from_arrays(*(D.geometric_transform(L, R, P, **kw) if kw else (L, R, P)), 1.0, clf.feature_config)
        out[name] = {"accuracy": _r((clf.predict_proba(X).argmax(1) == y_model).mean()),
                     "gate_accepts": _r(clf.ood.is_known(X).mean()) if clf.ood is not None else None}
    return out


def recorded_samples_eval(clf, samples_dir: Path, aspect: float = 4 / 3) -> dict | None:
    """Signer-independent check on landmark samples recorded in the Training Studio (another person,
    a webcam, the browser's MediaPipe): the engine's stateless static path (predict_once) per sample.

    Static samples whose label is one of the model's signs are scored per signer; recorded _NONE
    samples measure how often a non-sign is accepted as a sign. Studio recordings do not store the
    camera aspect, so the 4:3 default of the recorder / backend is used.
    """
    from backend.app.services.recognition.engine import EngineConfig, predict_once
    from ml.datasets.store import DatasetStore
    from ml.vocabulary import NONE_LABEL

    if not samples_dir or not Path(samples_dir).exists():
        return None
    store = DatasetStore(Path(samples_dir))
    metas = [m for m in store.list_samples()
             if (m.label in clf.labels and m.label != NONE_LABEL and m.kind == "static") or m.label == NONE_LABEL]
    signs = [m for m in metas if m.label != NONE_LABEL]
    nones = [m for m in metas if m.label == NONE_LABEL]
    out: dict = {"sample_store": str(samples_dir), "sign_samples": len(signs), "none_samples": len(nones),
                 "camera_aspect_assumed": round(aspect, 4)}
    if not metas:
        out["note"] = "no recorded samples of the trained signs; record some in the Training Studio"
        return out
    cfg = EngineConfig()
    per_signer: dict[str, list] = {}
    none_accepted = 0
    for m in metas:
        try:
            seq = store.load_sequence(m.id, verify_hash=m.sha256 or None)
        except Exception as exc:  # corrupted sample: report, never guess
            out.setdefault("unreadable", []).append(f"{m.id}: {exc}")
            continue
        seq.meta.setdefault("aspect", aspect)
        d = predict_once(seq, "static", clf, None, cfg, lambda g: True, dominant_hand=m.dominant_hand,
                         camera_aspect=aspect)
        if m.label == NONE_LABEL:
            none_accepted += int(d.status == "accepted")
        else:
            per_signer.setdefault(m.signer_id, []).append((d, m.label))
    if signs:
        allp = [x for v in per_signer.values() for x in v]
        out["overall"] = live_summary([d for d, _ in allp], [t for _, t in allp])
        out["overall"]["top1_accuracy"] = _r(np.mean([d.gloss == t or (d.alternatives and d.alternatives[0]["gloss"] == t)
                                                      for d, t in allp]))
        out["per_signer"] = {s: live_summary([d for d, _ in v], [t for _, t in v]) for s, v in per_signer.items()}
    if nones:
        out["none_accepted_as_sign_rate"] = _r(none_accepted / len(nones))
    return out


def convention_flags(per_class: dict, min_detected: int = 10, share: float = 0.8) -> list[dict]:
    """External classes whose detected images are mostly predicted as ONE other trained sign: a hint
    that the external images follow a different sign convention (to be checked by a person)."""
    flags = []
    for g, row in per_class.items():
        n = row.get("detected", 0)
        if n < min_detected or not row.get("predicted_as"):
            continue
        other, k = max(row["predicted_as"].items(), key=lambda kv: kv[1])
        if other != g and k / n >= share:
            flags.append({"external_class": g, "predicted_as": other, "share": _r(k / n)})
    return flags


# ---------------------------------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------------------------------
def audit(work: Path, model_id: str, out: Path | None = None, root: Path | None = None, gallery: bool = True,
          parity_samples: int = 300, seed: int = 0, samples_dir: Path | None = None) -> dict:
    run = RUNS / model_id
    clf = OnnxGestureClassifier(run)
    meta = clf.metadata
    data = D.load(work)
    rng = np.random.default_rng(seed)
    labels = clf.labels
    model_idx = {g: i for i, g in enumerate(labels)}
    gl = np.array(data.glosses)
    truth = gl[data.y]
    ym = np.array([model_idx.get(g, -1) for g in truth])
    part = external_partition(data.rel, data.y, data.split)
    out = out or (run / "audit")
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"model_id": model_id, "work": str(work), "generated_at": _now(),
                    "subset": "external_dev (the sealed half is never inspected here)"}
    warnings: list[str] = []

    # 1 ---- label mapping ----------------------------------------------------------------------
    req_path = work / "request.json"
    req = json.loads(req_path.read_text(encoding="utf-8")) if req_path.exists() else {}
    folder_gloss = {c["folder"]: c["gloss"] for c in req.get("classes", []) if c.get("gloss")}
    folders = np.array([str(r).replace("\\", "/").split("/", 1)[0] for r in data.rel])
    if folder_gloss:
        bad = [int(i) for i in range(len(folders)) if folder_gloss.get(folders[i]) != truth[i]]
    else:  # legacy alphabet dir: rule-based folder names
        from ml.datasets.isl_images.labels import folder_to_gloss
        bad = [int(i) for i in range(len(folders)) if folder_to_gloss(folders[i]) != truth[i]]
    labels_json = json.loads((run / "labels.json").read_text(encoding="utf-8")) if (run / "labels.json").exists() else {}
    import onnx

    props = {p.key: p.value for p in onnx.load(str(run / "model.onnx"), load_external_data=False).metadata_props}
    onnx_labels = json.loads(props["signova_labels"]) if "signova_labels" in props else None
    reg = json.loads((RUNS.parent / "registry.json").read_text(encoding="utf-8"))
    reg_labels = next((m.get("labels") for m in reg.get("models", []) if m["id"] == model_id), None)
    class_rows = labels_json.get("classes", [])
    folder_ok = all(set(c.get("source_folders", [])) <= {f for f, g in folder_gloss.items() if g == c["gloss"]}
                    for c in class_rows) if folder_gloss else None
    report["label_mapping"] = {
        "rows_whose_folder_maps_to_a_different_gloss": len(bad),
        "model_labels_equal_labels_json": labels_json.get("labels") == labels,
        "model_labels_equal_onnx_metadata": onnx_labels == labels if onnx_labels is not None else None,
        "model_labels_equal_registry": reg_labels == labels,
        "labels_json_source_folders_consistent": folder_ok,
        "class_index_order": "sorted gloss order, identical in metadata.json, labels.json, ONNX and registry"
        if labels == sorted(labels) else "custom order",
        "external_folders": {f: folder_gloss.get(f) for f in sorted(set(folders[data.split == "external"]))},
    }
    if bad or labels_json.get("labels") != labels or (onnx_labels is not None and onnx_labels != labels):
        warnings.append("LABEL MAPPING INCONSISTENT - see label_mapping")

    # 2 ---- feature parity: training path vs live engine path vs slot assignment vs ONNX/PyTorch --
    det = np.flatnonzero(data.n_hands > 0)
    pick = np.concatenate([rng.choice(np.flatnonzero((data.split == s) & (data.n_hands > 0)),
                                      size=min(parity_samples, int(((data.split == s) & (data.n_hands > 0)).sum())),
                                      replace=False) for s in ("train", "test", "external")
                           if ((data.split == s) & (data.n_hands > 0)).any()])
    Xtrain_path = features(data, pick)
    Xlive = np.stack([static_features(hold_sequence(data.left[i], data.right[i], data.present[i], data.aspect[i]),
                                      clf.feature_config, "right") for i in pick])
    Lc, Rc = D.aspect_corrected(data, pick)  # same image, MediaPipe left/right labels swapped
    swapped = D.features_from_arrays(Rc, Lc, data.present[pick][:, ::-1], 1.0, D.HANDS_CONFIG)
    p_onnx = clf.predict_proba(Xtrain_path)
    parity = {"samples": int(len(pick)),
              "max_abs_diff_training_vs_live_features": _r(np.abs(Xtrain_path - Xlive).max(), 8),
              "max_abs_diff_when_left_right_labels_swapped": _r(np.abs(Xtrain_path - swapped).max(), 8),
              "feature_fingerprint_model": meta.get("feature_fingerprint"),
              "feature_fingerprint_code": D.HANDS_CONFIG.fingerprint()}
    try:
        import torch

        from ml.training.models import build_model

        tm = build_model("static", clf.feature_config.static_dim, len(labels), meta.get("arch"))
        tm.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
        tm.eval()
        with torch.no_grad():
            p_torch = softmax(tm(torch.from_numpy(Xtrain_path)).numpy(), clf.temperature)
        parity["max_abs_diff_onnx_vs_pytorch_probability"] = _r(np.abs(p_onnx - p_torch).max(), 8)
    except Exception as exc:  # model.pt missing or architecture unknown: report, do not guess
        parity["onnx_vs_pytorch"] = f"not checked: {exc}"
    report["feature_parity"] = parity
    if parity["max_abs_diff_training_vs_live_features"] > 1e-4 or parity["max_abs_diff_when_left_right_labels_swapped"] > 1e-5:
        warnings.append("TRAINING / LIVE FEATURE MISMATCH - see feature_parity")
    if parity["feature_fingerprint_model"] != parity["feature_fingerprint_code"]:
        warnings.append("model was trained with a different feature configuration than the current code")

    # training reference set (complete training images of the model's classes)
    profile = D.hand_profile(data, data.split == "train")
    complete = D.complete_mask(data, profile)
    tr = np.flatnonzero((data.split == "train") & complete & (ym >= 0))
    te = np.flatnonzero((data.split == "test") & complete & (ym >= 0))
    partial = np.flatnonzero((data.split == "test") & ~complete & (data.n_hands > 0) & (ym >= 0))
    ext_all = np.flatnonzero((part == "external_dev") & (ym >= 0))
    ext = ext_all[data.n_hands[ext_all] > 0]
    if len(ext) == 0:
        report["external"] = {"images": int(len(ext_all)), "note": "no external images with a detected hand"}
        report["warnings"] = warnings
        (out / "external_audit.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        return report
    Xtr, Xte, Xext = features(data, tr), features(data, te), features(data, ext)
    yext = ym[ext]

    # 3 ---- the real live decision rule ------------------------------------------------------------
    dec_ext = live_decisions(clf, data, ext)
    report["live_rule"] = {
        "test_complete": live_summary(live_decisions(clf, data, te), list(truth[te])),
        "test_partial_hands": live_summary(live_decisions(clf, data, partial), list(truth[partial])),
        "external_dev": live_summary(dec_ext, list(truth[ext])),
        "rule": "engine.decide + guard_static (unknown-sign gate, two-handed sign needs two hands, hold agreement)",
    }

    report["robustness"] = robustness_check(clf, data, te, ym[te])
    report["recorded_signers"] = recorded_samples_eval(clf, samples_dir) if samples_dir else None

    # 4 ---- confusion, permutation, nearest neighbour, distance rank --------------------------------
    pe = clf.predict_proba(Xext)
    pred = pe.argmax(1)
    ext_classes = sorted(set(yext.tolist()))
    cm = np.zeros((len(ext_classes), len(labels)), np.int64)
    for t, p in zip(yext, pred):
        cm[ext_classes.index(int(t)), p] += 1
    no_hand = {labels[c]: int(((ym[ext_all] == c) & (data.n_hands[ext_all] == 0)).sum()) for c in ext_classes}
    rows = {}
    for k, c in enumerate(ext_classes):
        n = int(cm[k].sum())
        top = np.argsort(-cm[k])[:4]
        rows[labels[c]] = {"detected": n, "no_hand": no_hand[labels[c]],
                           "correct": int(cm[k, c]), "accuracy": _r(cm[k, c] / max(n, 1)),
                           "predicted_as": {labels[j]: int(cm[k, j]) for j in top if cm[k, j]},
                           "mean_confidence": _r(pe[yext == c].max(1).mean())}
    from scipy.optimize import linear_sum_assignment

    r_ind, c_ind = linear_sum_assignment(-cm)
    perm_acc = cm[r_ind, c_ind].sum() / max(cm.sum(), 1)
    # model-free check: nearest training images in the same feature space (standardized)
    mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-3)
    A, B = (Xtr - mu) / sd, (Xext - mu) / sd
    d2 = (B ** 2).sum(1)[:, None] - 2 * B @ A.T + (A ** 2).sum(1)[None, :]
    nn5 = np.argsort(d2, axis=1)[:, :5]
    knn_pred = np.array([np.bincount(ym[tr][r], minlength=len(labels)).argmax() for r in nn5])
    dist = _mahalanobis_all(clf.ood, Xext) if clf.ood is not None else None
    rank = None
    if dist is not None:
        order = np.argsort(dist, axis=1)
        rank = np.array([int(np.flatnonzero(order[i] == yext[i])[0]) + 1 for i in range(len(yext))])
    report["external"] = {
        "images": int(len(ext_all)), "hands_detected": int(len(ext)),
        "accuracy_on_detected": _r((pred == yext).mean()),
        "end_to_end_accuracy": _r((pred == yext).sum() / len(ext_all)),
        "per_class": rows,
        "label_permutation_test": {
            "best_one_to_one_relabelling": {labels[ext_classes[r]]: labels[c] for r, c in zip(r_ind, c_ind)},
            "accuracy_after_best_relabelling": _r(perm_acc),
            "reading": "a high value would mean a systematic label swap; compare with the per-class predictions"},
        "nearest_neighbour_check": {
            "accuracy_5nn_training_images": _r((knn_pred == yext).mean()),
            "agreement_with_model": _r((knn_pred == pred).mean()),
            "reading": "model-free: if the nearest training images carry the same wrong label, the data "
                       "(not the classifier) puts these hands closest to that sign"},
        "true_class_distance_rank": {labels[c]: _stats(rank[yext == c]) for c in ext_classes} if rank is not None else None,
        "ood_score": {"test": _stats(clf.ood.score(Xte)), "external_dev": _stats(clf.ood.score(Xext)),
                      "threshold": _r(clf.ood.threshold, 3)} if clf.ood is not None else None,
    }
    report["external"]["possible_convention_conflicts"] = convention_flags(rows)
    for f in report["external"]["possible_convention_conflicts"]:
        warnings.append(f"external {f['external_class']} is predicted as {f['predicted_as']} in {f['share']:.0%} of "
                        f"detected images: compare the images in external_failures.png with the training images "
                        f"of both signs - a different sign convention cannot be fixed by retraining")
    np.savetxt(out / "external_confusion.csv", cm, fmt="%d", delimiter=",",
               header="rows=" + ";".join(labels[c] for c in ext_classes) + " cols=" + ";".join(labels), comments="")
    _plot_confusion(cm, [labels[c] for c in ext_classes], labels, out / "external_confusion.png", model_id)

    # 5 ---- domain shift per class: train vs external ---------------------------------------------
    lm = np.load(work / "landmarks.npz")
    mp_label = lm["label"]
    g_tr, g_ext = _geometry(data, tr, Xtr), _geometry(data, ext, Xext)
    shift = {}
    for c in ext_classes:
        a, b = ym[tr] == c, yext == c
        ia, ib = tr[a], ext[b]
        shift[labels[c]] = {
            "train": {"images": int(a.sum()), "hands": profile.get(labels[c], {}).get("hands"),
                      "two_hand_rate": _r((data.n_hands[ia] == 2).mean()),
                      "mediapipe_label_Right_rate": _r((mp_label[ia, 0] == "Right").mean()),
                      "palm_normal_z": _stats(g_tr["palm_normal_z"][a]), "roll_deg": _stats(g_tr["roll_deg"][a]),
                      "hand_extent": _stats(g_tr["hand_extent"][a]),
                      "image_wh": sorted({f"{w}x{h}" for w, h in lm["wh"][ia]})[:3]},
            "external": {"images": int(b.sum()), "two_hand_rate": _r((data.n_hands[ib] == 2).mean()),
                         "mediapipe_label_Right_rate": _r((mp_label[ib, 0] == "Right").mean()),
                         "palm_normal_z": _stats(g_ext["palm_normal_z"][b]), "roll_deg": _stats(g_ext["roll_deg"][b]),
                         "hand_extent": _stats(g_ext["hand_extent"][b]),
                         "image_wh": sorted({f"{w}x{h}" for w, h in lm["wh"][ib]})[:3]},
        }
        # which TRAINING class does the external hand geometry resemble most? (roll + palm)
        pc = pred[b]
        if len(pc):
            j = int(np.bincount(pc, minlength=len(labels)).argmax())
            m = ym[tr] == j
            shift[labels[c]]["most_predicted_training_class"] = {
                "class": labels[j], "palm_normal_z": _stats(g_tr["palm_normal_z"][m]), "roll_deg": _stats(g_tr["roll_deg"][m])}
    report["domain_shift"] = shift

    # 6 ---- diagnostics: mirrored / rotated external landmarks (never used for training) ----------
    diag = {"mirrored": _r((clf.predict_proba(_transform(data, ext, mirror=True)).argmax(1) == yext).mean())}
    for deg in (-45, -30, -15, 15, 30, 45):
        diag[f"rotated_{deg:+d}deg"] = _r((clf.predict_proba(_transform(data, ext, rotate_deg=deg)).argmax(1) == yext).mean())
    diag["reading"] = ("accuracy on external_dev if every external hand were mirrored / rotated in the image plane; "
                       "a large jump would point to a handedness or orientation mismatch")
    report["diagnostics"] = diag

    # 7 ---- leakage, signers, partial hands --------------------------------------------------------
    split_info = json.loads((work / "split.json").read_text(encoding="utf-8")) if (work / "split.json").exists() else {}
    sig = np.load(work / "index.npz")["signer"] if "signer" in np.load(work / "index.npz").files else None
    lk = split_info.get("leakage_check") or {}
    report["leakage_and_signers"] = {
        "split_strategy": split_info.get("strategy"),
        "signer_independent": bool(split_info.get("signer_independent", False)),
        "signers_in_metadata": int(len({s for s in sig if s})) if sig is not None else 0,
        "test_near_identical_to_train": lk.get("test_near_duplicate_of_train_fraction"),
        "random_split_baseline": lk.get("random_split_baseline_fraction"),
        "perceptual_hash_near_duplicates": (lk.get("perceptual_hash") or {}).get("test_near_duplicate_of_train_fraction"),
    }
    pp = clf.predict_proba(features(data, partial)) if len(partial) else np.zeros((0, len(labels)))
    pairs: dict[str, int] = {}
    for t, p in zip(truth[partial], pp.argmax(1)):
        k = f"{t} -> {labels[p]}"
        pairs[k] = pairs.get(k, 0) + 1
    report["partial_hands"] = {"samples": int(len(partial)),
                               "most_common_predictions": dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:10])}

    if gallery:
        root = root or Path(req.get("root", ""))
        if root and root.exists():
            report["gallery"] = str(_gallery(data, clf, ext, pred, pe, dec_ext, tr, ym, nn5, root, out))
        else:
            report["gallery"] = "skipped: dataset root not found (pass --root)"
    report["warnings"] = warnings
    (out / "external_audit.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def _plot_confusion(cm: np.ndarray, rows: list[str], cols: list[str], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keep = np.flatnonzero(cm.sum(0) > 0)
    keep = np.union1d(keep, [cols.index(r) for r in rows if r in cols])
    frac = cm[:, keep] / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(keep), 1.4 + 0.55 * len(rows)))
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(keep)), [cols[j] for j in keep], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)), [f"{r} (n={cm[i].sum()})" for i, r in enumerate(rows)], fontsize=8)
    for i in range(len(rows)):
        for k, j in enumerate(keep):
            if cm[i, j]:
                ax.text(k, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if frac[i, k] > 0.5 else "black",
                        fontweight="bold" if cols[j] == rows[i] else "normal")
    ax.set_xlabel("predicted (only columns with predictions shown)")
    ax.set_ylabel("true (external_dev)")
    ax.set_title(f"External confusion matrix - {title}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _draw(img, data: D.LandmarkData, i: int):
    from PIL import ImageDraw

    d = ImageDraw.Draw(img)
    W, H = img.size
    for k, (hand, col) in enumerate(((data.left[i], (255, 80, 80)), (data.right[i], (60, 200, 255)))):
        if not data.present[i, k]:
            continue
        pts = [(float(x) * W, float(y) * H) for x, y, _ in hand]
        for a, b in HAND_EDGES:
            d.line([pts[a], pts[b]], fill=col, width=max(1, W // 160))
    return img


def _gallery(data, clf, ext, pred, pe, decisions, tr, ym, nn5, root: Path, out: Path, per_class: int = 4,
             tile: int = 220) -> Path:
    """Failed external predictions: the image with its landmarks, the nearest training image (the
    label it carries) and a training image of the true class."""
    from PIL import Image, ImageDraw

    labels = clf.labels
    yext = ym[ext]
    rows = []
    for c in sorted(set(yext.tolist())):
        bad = np.flatnonzero((yext == c) & (pred != c))
        for k in bad[np.linspace(0, len(bad) - 1, min(per_class, len(bad))).astype(int)] if len(bad) else []:
            same = tr[ym[tr] == c]
            rows.append((int(k), int(tr[nn5[k, 0]]), int(same[len(same) // 2])))
    sheet = Image.new("RGB", (tile * 3, (tile + 34) * max(len(rows), 1) + 20), "white")
    dr = ImageDraw.Draw(sheet)
    dr.text((4, 4), "external image (+landmarks) | nearest training image | training image of the TRUE class", fill="black")
    for r, (k, nn_i, true_i) in enumerate(rows):
        y0 = 20 + r * (tile + 34)
        i = ext[k]
        dec = decisions[k]
        caps = [f"true {labels[yext[k]]} -> {labels[pred[k]]} p={pe[k].max():.2f} live:{dec.status}",
                f"nearest train: {labels[ym[nn_i]]}", f"train {labels[ym[true_i]]}"]
        for col, (j, cap) in enumerate(zip((i, nn_i, true_i), caps)):
            im = _draw(Image.open(root / str(data.rel[j])).convert("RGB"), data, j)
            im.thumbnail((tile, tile))
            sheet.paste(im, (col * tile, y0 + 30))
            dr.text((col * tile + 2, y0 + 2), str(data.rel[j]), fill="gray")
            dr.text((col * tile + 2, y0 + 15), cap, fill="black")
    path = out / "external_failures.png"
    sheet.save(path)
    return path


# ---------------------------------------------------------------------------------------------------
# sealed final evaluation
# ---------------------------------------------------------------------------------------------------
def final(work: Path, model_ids: list[str], note: str = "") -> dict:
    data = D.load(work)
    part = external_partition(data.rel, data.y, data.split)
    sealed = np.flatnonzero(part == "external_sealed")
    gl = np.array(data.glosses)
    results = {}
    for mid in model_ids:
        clf = OnnxGestureClassifier(RUNS / mid)
        ok = np.array([g in clf.labels for g in gl[data.y[sealed]]])
        idx = sealed[ok]
        det = idx[data.n_hands[idx] > 0]
        truth = gl[data.y[det]]
        pred = np.array(clf.labels)[clf.predict_proba(features(data, det)).argmax(1)] if len(det) else np.array([])
        per = {}
        for g in sorted(set(gl[data.y[idx]])):
            m = truth == g
            per[g] = {"images": int((gl[data.y[idx]] == g).sum()), "detected": int(m.sum()),
                      "accuracy_on_detected": _r((pred[m] == g).mean()) if m.any() else None}
        decisions = live_decisions(clf, data, det)
        accepted: dict[str, int] = {}
        for d, t in zip(decisions, truth):
            if d.status == "accepted":
                accepted[f"{t} -> {d.gloss}"] = accepted.get(f"{t} -> {d.gloss}", 0) + 1
        results[mid] = {"images": int(len(idx)), "hands_detected": int(len(det)),
                        "accuracy_on_detected": _r((pred == truth).mean()) if len(det) else None,
                        "end_to_end_accuracy": _r((pred == truth).sum() / max(len(idx), 1)),
                        "per_class": per, "live_rule": live_summary(decisions, list(truth)),
                        "accepted_as": dict(sorted(accepted.items(), key=lambda kv: -kv[1]))}
    entry = {"at": _now(), "models": model_ids, "note": note, "results": results}
    ledger = work / "sealed_evaluations.json"
    log = json.loads(ledger.read_text(encoding="utf-8")) if ledger.exists() else []
    log.append(entry)
    ledger.write_text(json.dumps(log, indent=1), encoding="utf-8")
    entry["times_sealed_set_evaluated"] = len(log)
    return entry


def comparison_table(reports: dict[str, dict]) -> str:
    """Side-by-side key numbers of several audited models (same code, same data, same subsets)."""
    def g(rep, *path):
        for k in path:
            rep = rep.get(k) if isinstance(rep, dict) else None
        return rep

    def pct(v):
        return "-" if v is None else f"{100 * v:.1f}%"

    rows = [
        ("internal test accuracy (complete hands)", lambda r, e: pct(g(e, "metrics", "accuracy"))),
        ("internal test macro F1", lambda r, e: "-" if g(e, "metrics", "macro_f1") is None else f"{g(e, 'metrics', 'macro_f1'):.4f}"),
        ("live rule: test accepted", lambda r, e: pct(g(r, "live_rule", "test_complete", "accepted_rate"))),
        ("live rule: test wrong & accepted", lambda r, e: pct(g(r, "live_rule", "test_complete", "wrong_and_accepted_rate"))),
        ("one hand of 2-hand sign: wrong & accepted", lambda r, e: pct(g(r, "live_rule", "test_partial_hands", "wrong_and_accepted_rate"))),
        ("mirrored test: accuracy", lambda r, e: pct(g(r, "robustness", "mirrored", "accuracy"))),
        ("mirrored test: gate accepts", lambda r, e: pct(g(r, "robustness", "mirrored", "gate_accepts"))),
        ("roll +-15 deg: gate accepts (mean)", lambda r, e: pct(None if g(r, "robustness", "roll_-15deg") is None else
                                                              (g(r, "robustness", "roll_-15deg", "gate_accepts") +
                                                               g(r, "robustness", "roll_+15deg", "gate_accepts")) / 2)),
        ("yaw +-30 deg: accuracy (mean)", lambda r, e: pct(None if g(r, "robustness", "yaw_-30deg") is None else
                                                         (g(r, "robustness", "yaw_-30deg", "accuracy") +
                                                          g(r, "robustness", "yaw_+30deg", "accuracy")) / 2)),
        ("external_dev: accuracy on detected", lambda r, e: pct(g(r, "external", "accuracy_on_detected"))),
        ("external_dev: wrong & accepted", lambda r, e: pct(g(r, "live_rule", "external_dev", "wrong_and_accepted_rate"))),
        ("recorded other signers: accuracy", lambda r, e: pct(g(r, "recorded_signers", "overall", "top1_accuracy"))),
    ]
    ids = list(reports)
    w = max(len(n) for n, _ in rows) + 2
    lines = ["".ljust(w) + "".join(i[:28].ljust(30) for i in ids)]
    for name, fn in rows:
        vals = []
        for i in ids:
            ev_p = RUNS / i / "evaluation.json"
            ev = json.loads(ev_p.read_text(encoding="utf-8")) if ev_p.exists() else {}
            vals.append(fn(reports[i], ev))
        lines.append(name.ljust(w) + "".join(v.ljust(30) for v in vals))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", default=None, help="imported dataset folder (data/image_datasets/<id>)")
    ap.add_argument("--model-id", action="append", required=True)
    ap.add_argument("--root", default=None, help="dataset image folder (default: from request.json)")
    ap.add_argument("--out", default=None, help="output folder (default: <run>/audit)")
    ap.add_argument("--no-gallery", action="store_true")
    ap.add_argument("--samples-dir", default=str(ROOT / "ml" / "datasets" / "local"),
                    help="recorded Training Studio samples for the signer-independent check ('' = skip)")
    ap.add_argument("--recorded", action="store_true",
                    help="only evaluate the recorded Training Studio samples (another signer, webcam)")
    ap.add_argument("--aspect", type=float, default=4 / 3, help="camera aspect of the recorded samples")
    ap.add_argument("--final", action="store_true", help="evaluate the SEALED external half once (logged)")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    samples_dir = Path(a.samples_dir) if a.samples_dir else None
    if a.recorded:
        for mid in a.model_id:
            res = recorded_samples_eval(OnnxGestureClassifier(RUNS / mid), samples_dir, a.aspect)
            print(mid, json.dumps(res, indent=1))
        return 0
    if not a.work:
        ap.error("--work is required (except with --recorded)")
    work = Path(a.work)
    if a.final:
        res = final(work, a.model_id, a.note)
        print(json.dumps(res, indent=1))
        print(f"\nThe sealed external set has now been evaluated {res['times_sealed_set_evaluated']} time(s); "
              f"see {work / 'sealed_evaluations.json'}. Do not choose settings from these numbers.")
        return 0
    reports = {}
    for mid in a.model_id:
        rep = audit(work, mid, Path(a.out) if a.out else None, Path(a.root) if a.root else None, not a.no_gallery,
                    samples_dir=samples_dir)
        reports[mid] = rep
        print(json.dumps({k: rep[k] for k in ("label_mapping", "feature_parity", "external", "diagnostics",
                                              "warnings") if k in rep}, indent=1))
        print(f"\nfull report: {RUNS / mid / 'audit' / 'external_audit.json'}\n")
    print(comparison_table(reports))
    return 0


if __name__ == "__main__":
    sys.exit(main())
