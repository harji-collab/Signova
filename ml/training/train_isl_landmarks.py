"""Phase 3 - landmark MLP for the ISL alphabet/number image dataset (35 static classes).

Prerequisites (cached, run once):
    python -m ml.datasets.isl_images.analyze --root "<dataset>"
    python -m ml.datasets.isl_images.extract --root "<dataset>" --upscale-to 0 --min-detection 0.3
    python -m ml.datasets.isl_images.groups

Train, calibrate, evaluate, export ONNX (+ parity check), fit the unknown-sign gate and register
the model as a CANDIDATE (deploy explicitly afterwards):
    python -m ml.training.train_isl_landmarks

Uses SIGNOVA's shared feature code (ml/preprocessing/features.py, reference="hands"), so the
live recognition engine computes exactly the same features from browser landmarks.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml.datasets.isl_images import dataset as D
from ml.datasets.isl_images.labels import WORK_DIR
from ml.evaluation.metrics import classification_report, expected_calibration_error
from ml.models.classifier import OnnxGestureClassifier, softmax
from ml.models.ood import MahalanobisGate
from ml.models.registry import ModelRegistry
from ml.training.trainer import fit_temperature, set_seed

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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(WORK_DIR))
    ap.add_argument("--models-dir", default=str(ROOT / "ml" / "models"))
    ap.add_argument("--hidden", default="256,128,64")
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aug-copies", type=int, default=2, help="augmented copies per training image per epoch")
    ap.add_argument("--ood-quantile", type=float, default=0.95,
                    help="validation quantile for the unknown-sign gate (0.95 chosen on validation + train partials)")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--no-register", action="store_true")
    a = ap.parse_args()

    import torch
    from torch import nn

    from ml.training.export_onnx import export
    from ml.training.models import build_model

    t_start = time.time()
    set_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "cuda" if a.device in ("auto", "cuda") and torch.cuda.is_available() else "cpu"
    if a.device == "cuda" and device == "cpu":
        print("WARNING: CUDA requested but not available; training on CPU")
    data = D.load(Path(a.work))
    cfg = D.HANDS_CONFIG
    n_classes = len(data.glosses)
    profile = D.hand_profile(data, data.split == "train")
    complete = D.complete_mask(data, profile)

    def idx(split: str, require_complete: bool = True) -> np.ndarray:
        m = data.split == split
        return np.flatnonzero(m & complete) if require_complete else np.flatnonzero(m)

    tr, va, te = idx("train"), idx("val"), idx("test")
    ext = idx("external", require_complete=False)
    print(f"device={device}  train={len(tr)} val={len(va)} test(complete)={len(te)} external={len(ext)}")

    def feats(i: np.ndarray) -> np.ndarray:
        L, R = D.aspect_corrected(data, i)
        return D.features_from_arrays(L, R, data.present[i], 1.0, cfg)

    Xva, Xte = feats(va), feats(te)
    yva, yte = data.y[va], data.y[te]
    Ltr, Rtr = D.aspect_corrected(data, tr)
    Ptr, ytr = data.present[tr], data.y[tr]
    Xtr_plain = D.features_from_arrays(Ltr, Rtr, Ptr, 1.0, cfg)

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
    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(1, a.epochs + 1):
        # fresh augmentation every epoch: originals + `aug_copies` augmented copies
        parts, labels = [Xtr_plain], [ytr]
        for _ in range(a.aug_copies):
            L2, R2, P2 = D.augment(Ltr, Rtr, Ptr, rng)
            parts.append(D.features_from_arrays(L2, R2, P2, 1.0, cfg))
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
            vacc = float((vo.argmax(1) == yva_t).float().mean())
        rec = {"epoch": epoch, "train_loss": round(tot / len(Y), 5), "val_loss": round(vloss, 5),
               "train_accuracy": round(correct / len(Y), 4), "val_accuracy": round(vacc, 4)}
        history.append(rec)
        print(f"epoch {epoch:3d}  train_loss {rec['train_loss']:.4f}  train_acc {rec['train_accuracy']:.4f}  "
              f"val_loss {vloss:.4f}  val_acc {vacc:.4f}")
        if vloss < best - 1e-4:
            best, wait = vloss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= a.patience:
                print(f"early stopping at epoch {epoch}")
                break
    model.load_state_dict(best_state)  # type: ignore[arg-type]
    model.cpu().eval()

    def logits_of(X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(X)).numpy()

    lv, lt = logits_of(Xva), logits_of(Xte)
    T = fit_temperature(lv, yva)
    gate = MahalanobisGate.fit(Xtr_plain, ytr, Xva, quantile=a.ood_quantile)
    pt = softmax(lt, T)
    report = classification_report(yte, pt.argmax(1), data.glosses)
    m = report["metrics"]
    m["ece_uncalibrated"] = round(expected_calibration_error(softmax(lt, 1.0), yte), 4)
    m["ece_calibrated"] = round(expected_calibration_error(pt, yte), 4)
    m["temperature"] = T
    m["best_val_loss"] = round(best, 5)

    # end-to-end on ALL test images: no detection = error; incomplete detection classified as-is
    te_all = idx("test", require_complete=False)
    det = data.n_hands[te_all] > 0
    pred_all = np.full(len(te_all), -1)
    if det.any():
        pred_all[det] = logits_of(feats(te_all[det])).argmax(1)
    e2e_acc = float((pred_all == data.y[te_all]).mean())
    m["end_to_end_accuracy"] = round(e2e_acc, 4)

    # external domain-shift set (different people / backgrounds / cameras; classes C, I, O, V only)
    ext_det = ext[data.n_hands[ext] > 0]
    external = {"images": int(len(ext)), "hands_detected": int(len(ext_det))}
    if len(ext_det):
        pe = softmax(logits_of(feats(ext_det)), T)
        ye = data.y[ext_det]
        external["accuracy_on_detected"] = round(float((pe.argmax(1) == ye).mean()), 4)
        external["end_to_end_accuracy"] = round(float((pe.argmax(1) == ye).sum() / len(ext)), 4)
        external["per_class"] = {data.glosses[c]: {
            "images": int((data.y[ext] == c).sum()), "detected": int((ye == c).sum()),
            "accuracy_on_detected": round(float((pe.argmax(1)[ye == c] == c).mean()), 4)}
            for c in np.unique(data.y[ext])}
        external["live_decision_rule"] = selective_report(pe, ye, gate.is_known(feats(ext_det)))

    # incomplete detections of two-handed signs (one hand only): real images, not a learned sign
    part = np.flatnonzero(np.isin(data.split, ["test"]) & ~complete & (data.n_hands > 0))
    partial = {"samples": int(len(part))}
    if len(part):
        pp = softmax(logits_of(feats(part)), T)
        partial.update(selective_report(pp, data.y[part], gate.is_known(feats(part))))
        partial["ood_flagged_rate"] = round(float((~gate.is_known(feats(part))).mean()), 4)

    live = selective_report(pt, yte, gate.is_known(Xte))
    live_no_gate = selective_report(pt, yte, None)

    # ---- export, latency, register -------------------------------------------------------------
    registry = ModelRegistry(Path(a.models_dir))
    version = registry.next_version("static")
    model_id = a.model_id or f"static-v{version:03d}-isl-alnum-mlp-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    run = registry.run_dir(model_id)
    run.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), run / "model.pt")
    onnx_info = export(model, "static", cfg, run / "model.onnx")
    gate.save(run / "ood.npz")
    split_info = json.loads((Path(a.work) / "split.json").read_text(encoding="utf-8"))
    dataset_version = "isl-images:" + str(np.load(Path(a.work) / "landmarks.npz")["settings_key"])
    meta = {
        "model_id": model_id, "kind": "static", "version": version, "labels": data.glosses,
        "feature_config": cfg.to_dict(), "feature_fingerprint": cfg.fingerprint(), "temperature": T,
        "arch": arch, "architecture": "StaticMLP", "parameters": int(sum(p.numel() for p in model.parameters())),
        "dataset_version": dataset_version, "dataset": {
            "source": "user-supplied ISL alphabet/number image dataset (35 classes, folder labels)",
            "classes": data.glosses, "hand_profile": profile, "split_method": split_info["method"]},
        "seed": a.seed, "params": {k: v for k, v in vars(a).items() if k not in ("work", "models_dir")},
        "device": device, "onnx": onnx_info, "ood": {"method": "Mahalanobis (Ledoit-Wolf)", "quantile": a.ood_quantile,
                                                     "threshold": round(gate.threshold, 4)},
        "input_requirements": "SIGNOVA landmark frames (MediaPipe hands); pose/face not required. Send the camera "
                              "aspect ratio (width/height) for correct geometry.",
        "created_at": _now(), "torch_version": torch.__version__,
    }
    (run / "metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    clf = OnnxGestureClassifier(run)
    latency = clf.benchmark(runs=500)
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
    warnings = [
        "NOT signer-independent: the dataset has no signer metadata and the main source appears to be a single "
        "signer/background per class. Test accuracy measures unseen frames of the same recordings.",
        f"Leakage-controlled split: {split_info['leakage_check']['block_split_fraction_test_near_identical_to_train']:.1%}"
        " of test images are still near-identical to a training frame (random split would be "
        f"{split_info['leakage_check']['random_split_fraction_test_near_identical_to_train']:.1%}).",
        "No '_NONE' (non-sign) class in the data; unknown-gesture rejection relies on calibrated thresholds and "
        "the Mahalanobis gate. Record _NONE samples to strengthen it.",
        "Static alphabet/number signs only. J and Z are usually written with motion in ISL; this dataset only "
        "contains still images of them.",
    ]
    evaluation = {
        "model_id": model_id, "kind": "static", "dataset_version": dataset_version, "generated_at": _now(),
        "split": {"method": split_info["method"], "counts": split_info["counts"], "signer_independent": False,
                  "leakage_check": split_info["leakage_check"], "test_complete_detections": int(len(te)),
                  "test_all_images": int(len(te_all))},
        "metrics": m, "per_class": report["per_class"], "confusion_matrix": report["confusion_matrix"],
        "model_size_bytes": onnx_info["size_bytes"], "latency_ms": latency,
        "feature_extraction_ms_per_frame": round(feat_ms, 4), "gpu_latency_ms": gpu_latency,
        "live_decision_rule": {"with_ood_gate": live, "without_ood_gate": live_no_gate, "rule": DECISION},
        "external_domain_shift": external, "incomplete_two_hand_detections": partial,
        "comparison": None, "warnings": warnings, "training_history": history,
        "training_seconds": round(time.time() - t_start, 1),
    }
    (run / "evaluation.json").write_text(json.dumps(evaluation, indent=1), encoding="utf-8")
    print(json.dumps({"model_id": model_id, "metrics": m, "external": {k: v for k, v in external.items()
                                                                        if k != "per_class"},
                      "live_with_gate": live, "partial": partial, "latency_ms": latency, "gpu": gpu_latency},
                     indent=1))
    if not a.no_register:
        registry.register(model_id, "static", version, {
            "dataset_version": dataset_version, "labels": data.glosses, "feature_fingerprint": cfg.fingerprint(),
            "onnx_size_bytes": onnx_info["size_bytes"], "latency_ms_mean": latency["mean"], "temperature": T,
            "metrics": {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "macro_precision": m["macro_precision"],
                        "macro_recall": m["macro_recall"], "signer_independent": False,
                        "test_samples": m["test_samples"]}})
        print(f"registered candidate {model_id} (not deployed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
