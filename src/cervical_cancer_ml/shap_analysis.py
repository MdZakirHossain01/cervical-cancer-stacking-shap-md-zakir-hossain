"""SHAP explanations for the positive class, in one output format."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed

TREE_MODELS = ("decision_tree", "random_forest", "gradient_boosting", "xgboost")


@dataclass(frozen=True)
class Explanation:
    values: np.ndarray  # (rows, features)
    base: np.ndarray  # (rows,)
    feature_names: list
    output_space: str  # "probability" or "log_odds"


def select_background(x_train: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Deterministic background sample drawn from training rows only. Returns positions."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(len(x_train), size=min(size, len(x_train)), replace=False))


def _positive_class(values, base, rows: int):
    values = np.asarray(values)
    base = np.atleast_1d(np.asarray(base, dtype=float))
    if values.ndim == 3:  # (rows, features, classes)
        values = values[:, :, 1]
        base = base.reshape(-1, 2)[:, 1] if base.size % 2 == 0 else base
    if base.size == 1:
        base = np.full(rows, base[0])
    return values, base


def _exact(model, background: np.ndarray, x: np.ndarray):
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.ExactExplainer(lambda z: model.predict_proba(z)[:, 1], masker)
    result = explainer(x, silent=True)
    return result.values, result.base_values


def explain(
    name: str,
    model,
    background: np.ndarray,
    x: np.ndarray,
    feature_names,
    jobs: int = 1,
) -> Explanation:
    """Tree, linear or exact model-agnostic SHAP, chosen by model type."""
    if name in TREE_MODELS:
        explainer = shap.TreeExplainer(model)
        space = "log_odds" if name in ("gradient_boosting", "xgboost") else "probability"
        values, base = explainer.shap_values(x), explainer.expected_value
        if np.asarray(values).ndim == 3:
            base = np.asarray(base)[1]
            values = np.asarray(values)[:, :, 1]
    elif name == "logistic_regression":
        explainer = shap.LinearExplainer(model, background)
        values, base, space = explainer.shap_values(x), explainer.expected_value, "log_odds"
    else:  # stacking, SVM, MLP: exact Shapley values over all feature coalitions
        chunks = np.array_split(x, min(len(x), max(jobs, 1)))
        parts = Parallel(n_jobs=jobs)(delayed(_exact)(model, background, c) for c in chunks)
        values = np.concatenate([p[0] for p in parts])
        base = np.concatenate([np.atleast_1d(p[1]) for p in parts])
        space = "probability"
    values, base = _positive_class(values, base, len(x))
    if values.shape != (len(x), len(feature_names)):
        raise ValueError(f"SHAP shape {values.shape} does not match {len(feature_names)} features")
    return Explanation(values, base, list(feature_names), space)


def global_importance(explanation: Explanation) -> pd.Series:
    means = np.abs(explanation.values).mean(axis=0)
    return pd.Series(means, index=explanation.feature_names).sort_values(ascending=False)


def pick_cases(y_true, probability, threshold: float = 0.5) -> dict:
    """One representative position per outcome: the case with median probability, or None."""
    y_true = np.asarray(y_true)
    probability = np.asarray(probability, dtype=float)
    predicted = probability >= threshold
    masks = {
        "true_positive": (y_true == 1) & predicted,
        "true_negative": (y_true == 0) & ~predicted,
        "false_positive": (y_true == 0) & predicted,
        "false_negative": (y_true == 1) & ~predicted,
    }
    cases = {}
    for label, mask in masks.items():
        found = np.flatnonzero(mask)
        ordered = found[np.argsort(probability[found], kind="stable")]
        cases[label] = int(ordered[len(ordered) // 2]) if len(ordered) else None
    return cases
