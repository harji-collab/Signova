"""End-to-end training run shared by train_static.py and train_dynamic.py.

Steps (each reported to <run>/progress.json for the API / Training Studio):
  load frozen dataset version -> signer-independent split -> features (+ train-only augmentation)
  -> class-weighted training with early stopping -> temperature calibration on validation
  -> evaluation on the held-out test split -> ONNX export + parity check -> latency benchmark
  -> comparison with the currently deployed model -> registration as a *candidate*.

No step fabricates results: if data is insufficient the run stops with exit code 2 and an
explanation; nothing is registered.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.datasets.store import DatasetError, DatasetStore  # noqa: E402
from ml.evaluation.metrics import classification_report, expected_calibration_error  # noqa: E402
from ml.fsutil import replace_with_retry
from ml.models.classifier import OnnxGestureClassifier, softmax  # noqa: E402
from ml.models.registry import ModelRegistry  # noqa: E402
from ml.preprocessing.augment import AugmentConfig  # noqa: E402
from ml.preprocessing.features import FeatureConfig  # noqa: E402
from ml.preprocessing.preprocess import InsufficientDataError, LoadedDataset, build_arrays, load_dataset  # noqa: E402
from ml.preprocessing.splits import make_split  # noqa: E402
from ml.vocabulary import NONE_LABEL, Vocabulary  # noqa: E402


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Progress:
    def __init__(self, path: Path, epochs: int):
        self.path = path
        self.state = {"phase": "loading", "epoch": 0, "epochs": epochs, "message": "", "history": [],
                      "best_val_accuracy": None}
        self.write()

    def update(self, **kw) -> None:
        self.state.update(kw)
        self.write()
        if kw.get("message"):
            print(f"[{self.state['phase']}] {kw['message']}", flush=True)

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(self.state, fh)
        try:
            replace_with_retry(tmp, self.path)
        except PermissionError:
            # A reader held progress.json for seconds; skip this update rather than
            # failing the training run. The next update rewrites the full state.
            pass


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling (Guo et al. 2017) by minimizing validation NLL over a 1-D grid + refinement."""
    if len(y) < 2:
        return 1.0

    def nll(t: float) -> float:
        p = softmax(logits, t)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))

    grid = np.exp(np.linspace(np.log(0.05), np.log(10.0), 200))
    best = min(grid, key=nll)
    if best <= grid[2]:
        # NLL still falling at the lower edge: validation is perfectly separated, so T is not
        # identifiable and minimizing NLL would sharpen probabilities without limit. Keep T=1.
        return 1.0
    fine = np.linspace(best * 0.9, best * 1.1, 41)
    return float(round(min(fine, key=nll), 4))


def run(args: argparse.Namespace, kind: str) -> int:
    import torch
    from torch import nn

    from ml.training.export_onnx import export
    from ml.training.models import build_model

    t_start = time.time()
    models_dir = Path(args.models_dir)
    registry = ModelRegistry(models_dir)
    store = DatasetStore(Path(args.dataset_dir))
    vocab = Vocabulary(Path(args.vocabulary), strict=not args.allow_unvalidated)
    version_n = registry.next_version(kind)  # type: ignore[arg-type]
    model_id = args.model_id or f"{kind}-v{version_n:03d}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    run_dir = registry.run_dir(model_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    prog = Progress(run_dir / "progress.json", args.epochs)
    try:
        set_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        # ---- data ----------------------------------------------------------------------------------
        dv = args.dataset_version
        if dv == "new":
            labels = [e.gloss for e in vocab.entries() if vocab.is_usable(e.gloss)] + [NONE_LABEL]
            dv = store.create_version(note=f"cli: {kind} training", labels=labels)["version"]
        prog.update(message=f"loading dataset {dv}")
        ds: LoadedDataset = load_dataset(store, dv, kind, vocab, args.allow_unvalidated, args.min_per_class)
        for w in ds.warnings:
            print("warning:", w, flush=True)
        split = make_split(ds.y, ds.signers, seed=args.seed)
        if split.val.size == 0 or split.test.size == 0:
            raise InsufficientDataError("not enough samples to create validation and test splits; record more samples")
        cfg = FeatureConfig()
        aug = AugmentConfig(copies=args.augment_copies) if args.augment_copies > 0 else None
        Xtr, ytr, f1 = build_arrays(ds, split.train, cfg, aug, rng)
        Xva, yva, f2 = build_arrays(ds, split.val, cfg, None, rng)
        Xte, yte, f3 = build_arrays(ds, split.test, cfg, None, rng)
        if f1 + f2 + f3:
            print(f"warning: {f1 + f2 + f3} sample variants had no usable hand frames and were skipped", flush=True)
        n_classes = len(ds.labels)
        prog.update(phase="training", message=f"labels={ds.labels} train={len(ytr)} val={len(yva)} test={len(yte)} "
                                              f"split={split.strategy}")

        # ---- model ---------------------------------------------------------------------------------
        device = "cuda" if args.device in ("cuda", "auto") and torch.cuda.is_available() else "cpu"
        if args.device == "cuda" and device == "cpu":
            print("warning: CUDA requested but not available; training on CPU", flush=True)
        in_dim = Xtr.shape[-1]
        model = build_model(kind, in_dim, n_classes)
        model.norm.fit(torch.from_numpy(Xtr))
        model.to(device)
        counts = np.bincount(ytr, minlength=n_classes).astype(np.float32)
        weights = torch.tensor(len(ytr) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
        Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
        Xva_t, yva_t = torch.from_numpy(Xva).to(device), torch.from_numpy(yva).to(device)
        g = torch.Generator().manual_seed(args.seed)
        best_state, best_val, best_acc, patience = None, float("inf"), 0.0, 0
        history = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(len(ytr_t), generator=g)
            tot, correct, n = 0.0, 0, 0
            for i in range(0, len(perm), args.batch_size):
                b = perm[i:i + args.batch_size]
                xb, yb = Xtr_t[b].to(device), ytr_t[b].to(device)
                opt.zero_grad()
                out = model(xb)
                loss = loss_fn(out, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot += float(loss) * len(b)
                correct += int((out.argmax(1) == yb).sum())
                n += len(b)
            sched.step()
            model.eval()
            with torch.no_grad():
                vo = model(Xva_t)
                vloss = float(nn.functional.cross_entropy(vo, yva_t))
                vacc = float((vo.argmax(1) == yva_t).float().mean())
            rec = {"epoch": epoch, "train_loss": round(tot / n, 5), "val_loss": round(vloss, 5),
                   "train_accuracy": round(correct / n, 4), "val_accuracy": round(vacc, 4)}
            history.append(rec)
            if vloss < best_val - 1e-4:
                best_val, best_acc, patience = vloss, vacc, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
            prog.update(epoch=epoch, history=history, best_val_accuracy=round(best_acc, 4),
                        message=f"epoch {epoch}: loss {rec['train_loss']} val_loss {rec['val_loss']} val_acc {vacc:.3f}")
            if patience >= args.patience:
                prog.update(message=f"early stopping at epoch {epoch} (no val-loss improvement for {args.patience})")
                break
        model.load_state_dict(best_state)  # type: ignore[arg-type]
        model.cpu().eval()

        # ---- calibration + evaluation ----------------------------------------------------------------
        prog.update(phase="calibrating", message="fitting temperature on validation split")
        with torch.no_grad():
            val_logits = model(torch.from_numpy(Xva)).numpy()
            test_logits = model(torch.from_numpy(Xte)).numpy()
        T = fit_temperature(val_logits, yva)
        prog.update(phase="evaluating", message=f"temperature={T}; evaluating on {len(yte)} test samples")
        pred = test_logits.argmax(1)
        report = classification_report(yte, pred, ds.labels)
        report["metrics"]["ece_uncalibrated"] = round(expected_calibration_error(softmax(test_logits, 1.0), yte), 4)
        report["metrics"]["ece_calibrated"] = round(expected_calibration_error(softmax(test_logits, T), yte), 4)
        report["metrics"]["temperature"] = T
        report["metrics"]["best_val_accuracy"] = round(best_acc, 4)

        # ---- export -----------------------------------------------------------------------------------
        prog.update(phase="exporting", message="exporting ONNX")
        torch.save(model.state_dict(), run_dir / "model.pt")
        onnx_info = export(model, kind, cfg, run_dir / "model.onnx")
        meta = {
            "model_id": model_id, "kind": kind, "version": version_n, "labels": ds.labels,
            "feature_config": cfg.to_dict(), "feature_fingerprint": cfg.fingerprint(), "temperature": T,
            "dataset_version": ds.version, "split": split.summary(), "seed": args.seed,
            "params": {"epochs": args.epochs, "epochs_run": len(history), "lr": args.lr, "batch_size": args.batch_size,
                       "augment": AugmentConfig(copies=args.augment_copies).to_dict() if aug else None,
                       "min_per_class": args.min_per_class, "device": device},
            "architecture": type(model).__name__, "parameters": int(sum(p.numel() for p in model.parameters())),
            "onnx": onnx_info, "created_at": _now(), "torch_version": torch.__version__,
            "sample_ids": ds.sample_ids,
        }
        (run_dir / "metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        clf = OnnxGestureClassifier(run_dir)
        latency = clf.benchmark(runs=200)

        # ---- comparison with deployed model -------------------------------------------------------------
        comparison = compare_with_deployed(registry, kind, clf, Xte, yte, ds.labels)
        warnings = list(ds.warnings)
        if not split.signer_independent:
            warnings.append("Evaluation is NOT signer-independent (fewer than 3 signers or a class missing from "
                            "training signers): test samples come from people seen in training, so these "
                            "metrics are optimistic.")
        if len(yte) < 5 * n_classes:
            warnings.append(f"Small test set ({len(yte)} samples for {n_classes} classes): metrics have high variance.")
        evaluation = {
            "model_id": model_id, "kind": kind, "dataset_version": ds.version, "generated_at": _now(),
            "split": split.summary(), "metrics": report["metrics"], "per_class": report["per_class"],
            "confusion_matrix": report["confusion_matrix"], "model_size_bytes": onnx_info["size_bytes"],
            "latency_ms": latency, "comparison": comparison, "warnings": warnings,
            "training_history": history, "training_seconds": round(time.time() - t_start, 1),
        }
        (run_dir / "evaluation.json").write_text(json.dumps(evaluation, indent=1), encoding="utf-8")
        if args.no_register:
            prog.update(phase="done", message=f"finished (not registered): acc={report['metrics']['accuracy']}")
            return 0
        registry.register(model_id, kind, version_n, {  # type: ignore[arg-type]
            "dataset_version": ds.version, "labels": ds.labels, "feature_fingerprint": cfg.fingerprint(),
            "onnx_size_bytes": onnx_info["size_bytes"], "latency_ms_mean": latency["mean"], "temperature": T,
            "source": "samples",
            "metrics": {"accuracy": report["metrics"]["accuracy"], "macro_f1": report["metrics"]["macro_f1"],
                        "macro_precision": report["metrics"]["macro_precision"],
                        "macro_recall": report["metrics"]["macro_recall"],
                        "signer_independent": split.signer_independent, "test_samples": len(yte)},
        })
        prog.update(phase="done", message=f"registered candidate {model_id}: test accuracy "
                                          f"{report['metrics']['accuracy']}, macro-F1 {report['metrics']['macro_f1']}. "
                                          "Deploy explicitly after review.")
        return 0
    except (InsufficientDataError, DatasetError) as exc:
        prog.update(phase="failed", message=str(exc))
        return 2
    except Exception as exc:  # report every failure honestly
        traceback.print_exc()
        prog.update(phase="failed", message=f"{type(exc).__name__}: {exc}")
        return 1


def compare_with_deployed(registry: ModelRegistry, kind: str, candidate: OnnxGestureClassifier,
                          X: np.ndarray, y: np.ndarray, labels: list[str]) -> dict | None:
    """Evaluate the deployed model and the candidate on the SAME new test samples (shared labels only)."""
    dep = registry.deployed(kind)  # type: ignore[arg-type]
    if dep is None:
        return None
    try:
        old = OnnxGestureClassifier(registry.run_dir(dep["id"]))
    except Exception as exc:
        return {"deployed_model_id": dep["id"], "error": f"could not load deployed model: {exc}"}
    if old.feature_config.fingerprint() != candidate.feature_config.fingerprint():
        return {"deployed_model_id": dep["id"], "error": "feature configuration differs; not comparable"}
    shared = [lab for lab in labels if lab in old.labels]
    mask = np.isin(np.asarray(labels)[y], shared)
    if mask.sum() == 0:
        return {"deployed_model_id": dep["id"], "error": "no shared labels in the test set"}
    Xs, ys = X[mask], y[mask]
    true_names = np.asarray(labels)[ys]
    p_new = np.asarray(labels)[candidate.predict_proba(Xs).reshape(len(ys), -1).argmax(1)]
    p_old = np.asarray(old.labels)[old.predict_proba(Xs).reshape(len(ys), -1).argmax(1)]
    return {
        "deployed_model_id": dep["id"],
        "shared_labels": shared,
        "samples": int(mask.sum()),
        "candidate_accuracy": round(float((p_new == true_names).mean()), 4),
        "deployed_accuracy": round(float((p_old == true_names).mean()), 4),
        "note": "Both models evaluated on the candidate's held-out test samples restricted to shared labels.",
    }


def build_parser(kind: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=f"Train the {kind} gesture classifier ({'MLP' if kind == 'static' else 'GRU'}).")
    ap.add_argument("--dataset-dir", default=str(ROOT / "ml" / "datasets" / "local"))
    ap.add_argument("--models-dir", default=str(ROOT / "ml" / "models"))
    ap.add_argument("--vocabulary", default=str(ROOT / "ml" / "datasets" / "vocabulary.json"))
    ap.add_argument("--dataset-version", default="new", help="'new' (freeze current samples), 'latest' or vNNNN")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--augment-copies", type=int, default=4)
    ap.add_argument("--min-per-class", type=int, default=10)
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    ap.add_argument("--allow-unvalidated", action="store_true",
                    help="development only: include signs not yet validated (never use for a real deployment)")
    ap.add_argument("--no-register", action="store_true", help="train/evaluate but do not add to the registry")
    return ap


def main(kind: str) -> int:
    return run(build_parser(kind).parse_args(), kind)
