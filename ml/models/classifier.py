"""Inference-side classifier interface.

`GestureClassifier` is the contract the recognition engine depends on, so the static MLP,
the dynamic GRU or any future model (e.g. a transformer, or a different runtime) can be
swapped independently as long as it returns calibrated class probabilities.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from ml.models.ood import MahalanobisGate
from ml.preprocessing.features import FeatureConfig


@runtime_checkable
class GestureClassifier(Protocol):
    model_id: str
    kind: str  # "static" | "dynamic"
    labels: list[str]
    feature_config: FeatureConfig

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """x: (D,) for static or (L, D) for dynamic -> (n_classes,) calibrated probabilities."""
        ...


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / max(temperature, 1e-3)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class OnnxGestureClassifier:
    """ONNX Runtime classifier (CPU by default; CUDA provider used only if installed & requested)."""

    def __init__(self, run_dir: Path, providers: list[str] | None = None):
        import onnxruntime as ort

        self.run_dir = Path(run_dir)
        meta = json.loads((self.run_dir / "metadata.json").read_text(encoding="utf-8"))
        self.metadata = meta
        self.model_id: str = meta["model_id"]
        self.kind: str = meta["kind"]
        self.labels: list[str] = list(meta["labels"])
        self.temperature: float = float(meta.get("temperature", 1.0))
        self.feature_config = FeatureConfig.from_dict(meta["feature_config"])
        available = ort.get_available_providers()
        chosen = [p for p in (providers or ["CPUExecutionProvider"]) if p in available] or ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.run_dir / "model.onnx"), sess_options=opts, providers=chosen)
        self.input_name = self.session.get_inputs()[0].name
        self.expected_dim = (
            self.feature_config.static_dim if self.kind == "static" else self.feature_config.dynamic_dim
        )
        # optional unknown-sign gate and per-class hand count ("one"/"two"), when the run provides them
        self.ood: MahalanobisGate | None = (
            MahalanobisGate.load(self.run_dir / "ood.npz") if (self.run_dir / "ood.npz").exists() else None
        )
        profile = (meta.get("dataset") or {}).get("hand_profile") or {}
        self.hands_required: dict[str, int] = {g: (2 if v.get("hands") == "two" else 1) for g, v in profile.items()}

    def logits(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if x.shape[-1] != self.expected_dim:
            raise ValueError(f"feature dim {x.shape[-1]} != model input dim {self.expected_dim}")
        batch = x[None, ...] if x.ndim == (1 if self.kind == "static" else 2) else x
        return self.session.run(None, {self.input_name: batch})[0]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        out = softmax(self.logits(x), self.temperature)
        return out[0] if out.shape[0] == 1 else out

    def benchmark(self, runs: int = 200) -> dict:
        shape = (self.expected_dim,) if self.kind == "static" else (self.feature_config.sequence_length, self.expected_dim)
        x = np.random.default_rng(0).normal(size=shape).astype(np.float32)
        for _ in range(10):
            self.predict_proba(x)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            self.predict_proba(x)
            times.append((time.perf_counter() - t0) * 1000)
        arr = np.array(times)
        return {
            "mean": round(float(arr.mean()), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "runs": runs,
            "provider": self.session.get_providers()[0],
        }
