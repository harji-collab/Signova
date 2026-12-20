"""Classification metrics computed from real predictions only (scikit-learn based)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from ml.vocabulary import NONE_LABEL


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    if len(y) == 0:
        return float("nan")
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def classification_report(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    idx = list(range(len(labels)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=idx, zero_division=0)
    # Macro averages cover classes that were tested or predicted; a class with no test samples
    # has no measurable recall and is not averaged in as 0 (callers warn about such classes).
    # Predicting the non-sign class (_NONE) for a sign is a rejection: it lowers that sign's recall
    # (and accuracy), but _NONE itself is only scored when the test set contains _NONE samples.
    true_set = set(np.asarray(y_true).tolist())
    scored = sorted(true_set | {c for c in np.asarray(y_pred).tolist() if labels[c] != NONE_LABEL}) or idx
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=scored, average="macro", zero_division=0)
    _, _, wf, _ = precision_recall_fscore_support(y_true, y_pred, labels=scored, average="weighted", zero_division=0)
    return {
        "metrics": {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4) if len(y_true) else None,
            "macro_precision": round(float(mp), 4),
            "macro_recall": round(float(mr), 4),
            "macro_f1": round(float(mf), 4),
            "weighted_f1": round(float(wf), 4),
            "test_samples": int(len(y_true)),
        },
        "per_class": [
            {"label": labels[i], "precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
             "f1": round(float(f[i]), 4), "support": int(s[i])}
            for i in idx
        ],
        "confusion_matrix": {"labels": labels,
                             "matrix": confusion_matrix(y_true, y_pred, labels=idx).astype(int).tolist()},
    }
