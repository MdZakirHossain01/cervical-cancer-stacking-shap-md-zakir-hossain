"""Estimators and leakage-safe pipelines."""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .feature_selection import build_rfe
from .preprocessing import build_preprocessor

BASE_LEARNERS = ("gradient_boosting", "random_forest", "xgboost", "svm")
MODEL_NAMES = (
    "logistic_regression",
    "decision_tree",
    "mlp",
    "svm",
    "random_forest",
    "gradient_boosting",
    "xgboost",
    "stacking",
)


def build_estimator(name: str, seed: int, params: dict | None = None):
    params = dict(params or {})
    if "hidden_layer_sizes" in params:
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    if name == "logistic_regression":
        return LogisticRegression(max_iter=5000, random_state=seed, **params)
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed, **params)
    if name == "mlp":
        return MLPClassifier(max_iter=1000, random_state=seed, **params)
    if name == "svm":
        # Platt scaling; replaces the deprecated SVC(probability=True).
        return CalibratedClassifierCV(SVC(random_state=seed, **params), ensemble=False, cv=5)
    if name == "random_forest":
        settings = {"n_estimators": 300, **params}
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **settings)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=seed, **params)
    if name == "xgboost":
        return XGBClassifier(random_state=seed, eval_metric="logloss", n_jobs=1, **params)
    raise ValueError(f"Unknown model: {name}")


def build_smote(seed: int, k_neighbors: int = 5) -> SMOTE:
    return SMOTE(random_state=seed, k_neighbors=k_neighbors)


def build_classifier(name: str, seed: int, params: dict, folds: int = 5, k_neighbors: int = 5):
    """The step that follows feature selection.

    Single models: SMOTE then estimator. Stacking: each base learner applies SMOTE inside
    its own internal folds, so the logistic meta-learner is trained on out-of-fold
    probabilities of real rows only (no synthetic neighbour of a held-out row is seen).
    """
    if name != "stacking":
        return Pipeline(
            [
                ("smote", build_smote(seed, k_neighbors)),
                ("model", build_estimator(name, seed, params.get(name))),
            ]
        )
    estimators = [
        (base, build_classifier(base, seed, params, folds, k_neighbors)) for base in BASE_LEARNERS
    ]
    meta = LogisticRegression(max_iter=5000, random_state=seed, **params.get("stacking", {}))
    return StackingClassifier(
        estimators=estimators,
        final_estimator=meta,
        stack_method="predict_proba",
        cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
    )


def build_selector(numeric, categorical, project: dict) -> Pipeline:
    seed = project["evaluation"]["random_seed"]
    selection = project["feature_selection"]
    return Pipeline(
        [
            ("preprocess", build_preprocessor(numeric, categorical, project["encoding"]["mode"])),
            (
                "rfe",
                build_rfe(selection["n_features_to_select"], seed, selection["n_estimators"]),
            ),
        ]
    )


def build_pipeline(name: str, numeric, categorical, project: dict, params: dict) -> Pipeline:
    """Full preprocessing -> RFE -> (SMOTE) -> model pipeline."""
    selector = build_selector(numeric, categorical, project)
    classifier = build_classifier(
        name,
        project["evaluation"]["random_seed"],
        params,
        project["evaluation"]["cv_folds"],
        project["imbalance"]["k_neighbors"],
    )
    return Pipeline([*selector.steps, ("classifier", classifier)])


def build_models(seed: int) -> dict:
    """Untuned estimators for every baseline plus the stacking ensemble."""
    models = {n: build_estimator(n, seed) for n in MODEL_NAMES if n != "stacking"}
    return {**models, "stacking": build_classifier("stacking", seed, {})}
