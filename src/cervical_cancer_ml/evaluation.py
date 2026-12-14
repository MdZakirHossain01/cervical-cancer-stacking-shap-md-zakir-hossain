"""Metrics, confidence intervals and checks on reported values."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

METRICS = (
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "pr_auc",
    "balanced_accuracy",
    "brier",
)


def counts(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def specificity(y_true, y_pred) -> float:
    c = counts(y_true, y_pred)
    total = c["tn"] + c["fp"]
    return c["tn"] / total if total else float("nan")


def compute_metrics(y_true, probability, threshold: float = 0.5) -> dict:
    """Positive class is Biopsy = 1. Ranking metrics are NaN if one class is absent."""
    y_true = np.asarray(y_true)
    probability = np.asarray(probability, dtype=float)
    predicted = (probability >= threshold).astype(int)
    both = len(np.unique(y_true)) == 2
    return {
        "accuracy": accuracy_score(y_true, predicted),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "specificity": specificity(y_true, predicted),
        "f1": f1_score(y_true, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probability) if both else float("nan"),
        "pr_auc": average_precision_score(y_true, probability) if both else float("nan"),
        "balanced_accuracy": balanced_accuracy_score(y_true, predicted) if both else float("nan"),
        "brier": brier_score_loss(y_true, probability),
    }


def bootstrap_intervals(y_true, probability, threshold: float, resamples: int, seed: int) -> dict:
    """Stratified percentile bootstrap 95% intervals."""
    y_true = np.asarray(y_true)
    probability = np.asarray(probability, dtype=float)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y_true == label) for label in (0, 1)]
    draws = []
    for _ in range(resamples):
        index = np.concatenate([rng.choice(g, len(g)) for g in groups if len(g)])
        draws.append(compute_metrics(y_true[index], probability[index], threshold))
    return {
        m: tuple(float(v) for v in np.nanpercentile([d[m] for d in draws], [2.5, 97.5]))
        for m in METRICS
    }


def best_f1_threshold(y_true, probability) -> float:
    """Choose a threshold from out-of-fold training predictions only."""
    y_true = np.asarray(y_true)
    probability = np.asarray(probability, dtype=float)
    candidates = np.unique(probability)
    scores = [f1_score(y_true, probability >= t, zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def attainable(percent: float, denominator: int) -> bool:
    """Can some k/denominator round (2 d.p.) to this percentage?"""
    nearest = round(percent / 100 * denominator)
    return abs(100 * nearest / denominator - percent) < 0.005 + 1e-9


def smallest_denominator(percent: float, limit: int = 100_000) -> int | None:
    return next((n for n in range(1, limit + 1) if attainable(percent, n)), None)
