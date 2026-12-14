"""Optuna tuning on training folds only. The test split is never passed to this module."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .feature_selection import selected_names
from .models import build_classifier, build_selector

SCORERS = {"average_precision": average_precision_score, "roc_auc": roc_auc_score}


@dataclass(frozen=True)
class Fold:
    """One training fold with preprocessing and RFE already fitted on its fit rows."""

    number: int
    x_fit: np.ndarray
    y_fit: np.ndarray
    x_valid: np.ndarray
    y_valid: np.ndarray
    valid_ids: np.ndarray
    selected: tuple


def jobs_of(project: dict) -> int:
    return int(project.get("compute", {}).get("jobs", 1))


def _prepare_one(number, fit, valid, x, y, numeric, categorical, project) -> Fold:
    selector = build_selector(numeric, categorical, project)
    x_fit = selector.fit_transform(x.iloc[fit], y.iloc[fit])
    return Fold(
        number,
        x_fit,
        y.iloc[fit].to_numpy(),
        selector.transform(x.iloc[valid]),
        y.iloc[valid].to_numpy(),
        x.index[valid].to_numpy(),
        tuple(selected_names(selector)),
    )


def _fit_predict(classifier, fold: Fold):
    fitted = clone(classifier).fit(fold.x_fit, fold.y_fit)
    return fitted.predict_proba(fold.x_valid)[:, 1]


def prepare_folds(x: pd.DataFrame, y: pd.Series, numeric, categorical, project) -> list[Fold]:
    seed = project["evaluation"]["random_seed"]
    splitter = StratifiedKFold(project["evaluation"]["cv_folds"], shuffle=True, random_state=seed)
    return Parallel(n_jobs=jobs_of(project))(
        delayed(_prepare_one)(number, fit, valid, x, y, numeric, categorical, project)
        for number, (fit, valid) in enumerate(splitter.split(x, y), start=1)
    )


def fold_probabilities(name: str, folds: list[Fold], project: dict, params: dict):
    """(fold, positive-class probabilities) for each validation fold."""
    classifier = build_classifier(
        name,
        project["evaluation"]["random_seed"],
        params,
        project["evaluation"]["cv_folds"],
        project["imbalance"]["k_neighbors"],
    )
    probabilities = Parallel(n_jobs=jobs_of(project))(
        delayed(_fit_predict)(classifier, fold) for fold in folds
    )
    return list(zip(folds, probabilities, strict=True))


def _suggest(trial: optuna.Trial, space: dict) -> dict:
    values = {}
    for key, spec in space.items():
        kind = spec["type"]
        if kind == "int":
            values[key] = trial.suggest_int(key, spec["low"], spec["high"])
        elif kind in ("float", "logfloat"):
            values[key] = trial.suggest_float(
                key, spec["low"], spec["high"], log=kind == "logfloat"
            )
        elif kind == "cat":
            labels = ["-".join(map(str, c)) for c in spec["choices"]]
            chosen = trial.suggest_categorical(key, labels)
            values[key] = spec["choices"][labels.index(chosen)]
        else:
            raise ValueError(f"Unknown search-space type: {kind}")
    return values


def tune_model(
    name: str,
    folds: list[Fold],
    project: dict,
    space: dict,
    n_trials: int,
    objective_name: str = "average_precision",
    fixed_params: dict | None = None,
):
    """Return (best parameters, trial history, study) for one model."""
    scorer = SCORERS[objective_name]
    fixed = dict(fixed_params or {})

    def objective(trial):
        values = _suggest(trial, space)
        trial.set_user_attr("params", values)
        params = {**fixed, name: values}
        scores = [scorer(f.y_valid, p) for f, p in fold_probabilities(name, folds, project, params)]
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=project["evaluation"]["random_seed"])
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    history = pd.DataFrame(
        {
            "model": name,
            "trial": [t.number for t in study.trials],
            "objective": objective_name,
            "value": [t.value for t in study.trials],
            "params": [str(t.user_attrs["params"]) for t in study.trials],
        }
    )
    return study.best_trial.user_attrs["params"], history, study
