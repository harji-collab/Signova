"""Out-of-distribution gate for static classifiers (unknown-sign rejection).

A softmax classifier always picks *some* class, even for a hand pose it never saw. When the
training data has no "_NONE" (non-sign) class, calibrated probabilities alone cannot reliably
reject arbitrary hand shapes. This gate measures how far a feature vector is from the training
distribution:

    score(x) = min_c  Mahalanobis(z(x), mu_c; Sigma)        z = standardized features
    Sigma    = Ledoit-Wolf shrunk covariance pooled over classes (within-class scatter)

The threshold is the `quantile` of scores on held-out VALIDATION samples of the known classes,
so e.g. quantile 0.99 rejects ~1% of genuine in-distribution signs by construction and rejects
inputs that are further from every class than 99% of real signs. The resulting acceptance
rates on test / external data are measured and reported, never assumed.

Stored next to the model as ood.npz; ml.models.classifier.OnnxGestureClassifier loads it when present.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class MahalanobisGate:
    def __init__(self, mean: np.ndarray, std: np.ndarray, centroids: np.ndarray, precision: np.ndarray,
                 threshold: float, quantile: float):
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.centroids = centroids.astype(np.float32)
        self.precision = precision.astype(np.float32)
        self.threshold = float(threshold)
        self.quantile = float(quantile)

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, quantile: float = 0.99) -> "MahalanobisGate":
        from sklearn.covariance import LedoitWolf

        mean = X.mean(axis=0)
        std = np.maximum(X.std(axis=0), 1e-3)
        Z = (X - mean) / std
        classes = np.unique(y)
        centroids = np.stack([Z[y == c].mean(axis=0) for c in classes])
        resid = Z - centroids[np.searchsorted(classes, y)]
        lw = LedoitWolf().fit(resid)
        gate = cls(mean, std, centroids, lw.precision_, threshold=np.inf, quantile=quantile)
        gate.threshold = float(np.quantile(gate.score(X_val), quantile))
        return gate

    def score(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, np.float32))
        Z = (X - self.mean) / self.std
        out = np.empty(len(Z), np.float32)
        for s in range(0, len(Z), 4096):
            d = Z[s:s + 4096, None, :] - self.centroids[None, :, :]          # (b, C, D)
            m = np.einsum("bcd,de,bce->bc", d, self.precision, d, optimize=True)
            out[s:s + 4096] = np.sqrt(np.maximum(m.min(axis=1), 0.0))
        return out

    def is_known(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) <= self.threshold

    def save(self, path: Path) -> None:
        np.savez_compressed(path, mean=self.mean, std=self.std, centroids=self.centroids, precision=self.precision,
                            threshold=np.float32(self.threshold), quantile=np.float32(self.quantile))

    @classmethod
    def load(cls, path: Path) -> "MahalanobisGate":
        with np.load(path, allow_pickle=False) as z:
            return cls(z["mean"], z["std"], z["centroids"], z["precision"], float(z["threshold"]), float(z["quantile"]))
