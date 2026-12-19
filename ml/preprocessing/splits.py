"""Reproducible, signer-independent train/validation/test splits.

Sign recognition models that are evaluated on the same people they were trained on report
inflated accuracy. When >= 3 signers exist, whole signers are assigned to splits (no signer
appears in two splits). With fewer signers a stratified per-sample split is used and the
result is explicitly flagged `signer_independent: false` in every metrics report.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    signer_independent: bool
    strategy: str
    signers: dict

    def summary(self) -> dict:
        return {
            "strategy": self.strategy,
            "signer_independent": self.signer_independent,
            "sizes": {"train": int(self.train.size), "val": int(self.val.size), "test": int(self.test.size)},
            "signers": self.signers,
        }


def _stratified(labels: np.ndarray, rng: np.random.Generator, val_frac: float, test_frac: float):
    train, val, test = [], [], []
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        rng.shuffle(idx)
        n = idx.size
        n_test = max(1, int(round(n * test_frac))) if n >= 3 else 0
        n_val = max(1, int(round(n * val_frac))) if n - n_test >= 2 else 0
        test.extend(idx[:n_test])
        val.extend(idx[n_test:n_test + n_val])
        train.extend(idx[n_test + n_val:])
    return np.array(sorted(train)), np.array(sorted(val)), np.array(sorted(test))


def make_split(
    labels: np.ndarray,
    signers: np.ndarray,
    seed: int = 42,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    min_signers_for_independence: int = 3,
) -> Split:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    signers = np.asarray(signers)
    uniq = sorted(set(signers.tolist()))
    if len(uniq) >= min_signers_for_independence:
        order = list(uniq)
        rng.shuffle(order)
        n = len(order)
        n_test = max(1, int(round(n * test_frac)))
        n_val = max(1, int(round(n * val_frac)))
        if n_test + n_val >= n:
            n_test, n_val = 1, 1
        test_s, val_s, train_s = order[:n_test], order[n_test:n_test + n_val], order[n_test + n_val:]
        idx = np.arange(labels.size)
        sp = Split(
            train=idx[np.isin(signers, train_s)],
            val=idx[np.isin(signers, val_s)],
            test=idx[np.isin(signers, test_s)],
            signer_independent=True,
            strategy="signer_holdout",
            signers={"train": sorted(train_s), "val": sorted(val_s), "test": sorted(test_s)},
        )
        # every class must appear in training; otherwise fall back (honestly flagged)
        if set(np.unique(labels[sp.train])) == set(np.unique(labels)):
            return sp
    tr, va, te = _stratified(labels, rng, val_frac, test_frac)
    return Split(
        train=tr, val=va, test=te, signer_independent=False, strategy="stratified_random",
        signers={"all": uniq},
    )
