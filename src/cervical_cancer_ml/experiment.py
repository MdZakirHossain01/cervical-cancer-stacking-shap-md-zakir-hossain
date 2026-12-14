"""Training, evaluation and sensitivity analyses."""

from __future__ import annotations

from collections import Counter

import joblib
import numpy as np
import optuna
import pandas as pd
from imblearn.pipeline import Pipeline
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from . import reporting
from .data import SCREENING_COLUMNS, audit_dataset, load_dataset, split_data
from .evaluation import (
    METRICS,
    best_f1_threshold,
    bootstrap_intervals,
    compute_metrics,
    counts,
)
from .feature_selection import ranking_table, selected_names
from .models import (
    BASE_LEARNERS,
    MODEL_NAMES,
    build_classifier,
    build_selector,
    build_smote,
)
from .tuning import fold_probabilities, jobs_of, prepare_folds, tune_model


def audit(cfg):
    data = load_dataset(cfg.data_path)
    spec = cfg.project["dataset"]
    summary = audit_dataset(data, spec["expected_rows"], spec["expected_feature_count"])
    reporting.write_json(cfg.dir("artifacts/manifests") / "dataset_manifest.json", summary)
    reporting.audit_tables(cfg, data, summary)
    return data, summary


def _prediction_frame(ids, y, probability, model, split, fold, seed, threshold):
    return pd.DataFrame(
        {
            "row_id": ids,
            "y_true": np.asarray(y),
            "y_pred": (probability >= threshold).astype(int),
            "probability": probability,
            "split": split,
            "fold": fold,
            "seed": seed,
            "model": model,
        }
    )


def tune_all(cfg, folds, n_trials: int):
    objective = cfg.models["tuning"]["objective"]
    best, histories, importances = {}, [], []
    for name in MODEL_NAMES:  # stacking is last, so base parameters already exist
        print(f"tuning {name} ({n_trials} trials)", flush=True)
        params, history, study = tune_model(
            name,
            folds,
            cfg.project,
            cfg.models["search_spaces"][name],
            n_trials,
            objective,
            fixed_params=best,
        )
        best[name] = params
        histories.append(history)
        if len(study.trials) > 2 and history["value"].nunique() > 1:
            evaluator = optuna.importance.FanovaImportanceEvaluator(seed=cfg.seed)
            found = optuna.importance.get_param_importances(study, evaluator=evaluator)
            importances += [
                {"model": name, "parameter": key, "importance": value}
                for key, value in found.items()
            ]
    reporting.write_json(
        cfg.dir("artifacts/metrics") / "best_params.json",
        {"objective": objective, "n_trials": n_trials, "seed": cfg.seed, "params": best},
    )
    reporting.write_table(cfg, "table_11_optuna_trials", pd.concat(histories))
    reporting.write_table(
        cfg,
        "table_17_optuna_param_importance",
        pd.DataFrame(importances, columns=["model", "parameter", "importance"]),
    )
    return best


def cross_validate(cfg, folds, best):
    threshold = cfg.project["evaluation"]["threshold"]
    rows, predictions = [], []
    for name in MODEL_NAMES:
        print(f"cross-validating {name}", flush=True)
        for fold, probability in fold_probabilities(name, folds, cfg.project, best):
            metrics = compute_metrics(fold.y_valid, probability, threshold)
            rows.append({"model": name, "fold": fold.number, **metrics})
            predictions.append(
                _prediction_frame(
                    fold.valid_ids,
                    fold.y_valid,
                    probability,
                    name,
                    "cv",
                    fold.number,
                    cfg.seed,
                    threshold,
                )
            )
    per_fold = pd.DataFrame(rows)
    summary = per_fold.groupby("model", sort=False)[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    reporting.write_table(cfg, "table_07_cv_metrics", summary.reset_index())
    reporting.write_table(cfg, "table_07b_cv_metrics_by_fold", per_fold)
    return pd.concat(predictions)


def evaluate_test(cfg, data, split, best, oof):
    x_train, x_test, y_train, y_test = split
    evaluation = cfg.project["evaluation"]
    threshold = evaluation["threshold"]
    test_rows, confusion, thresholds, predictions, fitted = [], [], [], [], {}
    selector = build_selector(data.numeric, data.categorical, cfg.project)
    selected = selector.fit_transform(x_train, y_train)
    for name in MODEL_NAMES:
        print(f"fitting final {name}", flush=True)
        classifier = build_classifier(
            name,
            cfg.seed,
            best,
            evaluation["cv_folds"],
            cfg.project["imbalance"]["k_neighbors"],
        ).fit(selected, y_train)
        model = Pipeline([*selector.steps, ("classifier", classifier)])
        fitted[name] = model
        probability = model.predict_proba(x_test)[:, 1]
        metrics = compute_metrics(y_test, probability, threshold)
        intervals = bootstrap_intervals(
            y_test, probability, threshold, evaluation["bootstrap_resamples"], cfg.seed
        )
        row = {"model": name, "n_test": len(y_test), "n_positive": int(y_test.sum())}
        for metric in METRICS:
            row[metric] = metrics[metric]
            row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = intervals[metric]
        test_rows.append(row)
        confusion.append(
            {"model": name, "threshold": threshold, **counts(y_test, probability >= threshold)}
        )
        own = oof[oof["model"] == name]
        tuned = best_f1_threshold(own["y_true"], own["probability"])
        for label, value in (("fixed", threshold), ("best_f1_on_training_oof", tuned)):
            scored = compute_metrics(y_test, probability, value)
            thresholds.append(
                {
                    "model": name,
                    "threshold_rule": label,
                    "threshold": value,
                    **{m: scored[m] for m in METRICS},
                    **counts(y_test, probability >= value),
                }
            )
        predictions.append(
            _prediction_frame(
                x_test.index, y_test, probability, name, "test", 0, cfg.seed, threshold
            )
        )
        joblib.dump(model, cfg.dir("artifacts/models") / f"{name}.joblib")
    test = pd.DataFrame(test_rows)
    reporting.write_table(cfg, "table_08_test_metrics", test)
    reporting.write_table(cfg, "table_09_confusion_matrix", pd.DataFrame(confusion))
    reporting.write_table(cfg, "table_10_roc_pr_calibration_metrics", pd.DataFrame(thresholds))
    _save_predictions(cfg, oof, pd.concat(predictions), fitted["stacking"], x_test)
    return test, fitted


def _save_predictions(cfg, oof, test, stacking, x_test):
    folder = cfg.dir("artifacts/predictions")
    oof.to_csv(folder / "cv_predictions.csv", index=False, lineterminator="\n")
    test.to_csv(folder / "test_predictions.csv", index=False, lineterminator="\n")
    classifier = stacking.named_steps["classifier"]
    base = classifier.transform(stacking[:-1].transform(x_test))
    frame = pd.DataFrame(base, columns=list(BASE_LEARNERS))
    frame.insert(0, "row_id", x_test.index)
    frame["meta_probability"] = stacking.predict_proba(x_test)[:, 1]
    frame.to_csv(folder / "stacking_base_predictions.csv", index=False, lineterminator="\n")
    meta = classifier.final_estimator_
    reporting.write_json(
        cfg.dir("artifacts/metrics") / "stacking_meta_learner.json",
        {
            "intercept": float(meta.intercept_[0]),
            "coefficients": dict(zip(BASE_LEARNERS, map(float, meta.coef_[0]), strict=True)),
            "selected_features": selected_names(stacking),
        },
    )


def selection_tables(cfg, data, folds, fitted):
    ranking = ranking_table(fitted["stacking"], list(data.features.columns))
    reporting.write_table(cfg, "table_05_rfe_ranking", ranking)
    frequency = Counter(name for fold in folds for name in fold.selected)
    final = selected_names(fitted["stacking"])
    names = list(dict.fromkeys([*final, *(n for n, _ in frequency.most_common())]))
    table = pd.DataFrame(
        {
            "transformed_feature": names,
            "in_final_model": [n in final for n in names],
            "folds_selected": [frequency[n] for n in names],
            **{f"fold_{f.number}": [n in f.selected for n in names] for f in folds},
        }
    )
    reporting.write_table(cfg, "table_06_selected_features", table)


def class_table(cfg, data, split):
    _, _, y_train, y_test = split
    negatives = int((y_train == 0).sum())
    sets = [
        ("full dataset", data.target),
        ("training split", y_train),
        ("test split (never resampled)", y_test),
    ]
    rows = [
        {"set": label, "negative": int((y == 0).sum()), "positive": int((y == 1).sum())}
        for label, y in sets
    ]
    rows.append(
        {
            "set": "training split after SMOTE (training only)",
            "negative": negatives,
            "positive": negatives,
        }
    )
    reporting.write_table(cfg, "table_03_class_distribution", pd.DataFrame(rows))


def _variant_data(cfg, data, columns=None, drop_duplicates=False, mode=None):
    """Split, then fit preprocessing and RFE on the training rows of this variant."""
    features, target = data.features, data.target
    if drop_duplicates:
        keep = ~features.assign(_y=target).duplicated()
        features, target = features[keep], target[keep]
    if columns is not None:
        features = features[columns]
    project = {**cfg.project, "encoding": {"mode": mode}} if mode else cfg.project
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=project["evaluation"]["test_size"],
        random_state=cfg.seed,
        stratify=target,
    )
    numeric = [c for c in data.numeric if c in features.columns]
    categorical = [c for c in data.categorical if c in features.columns]
    selector = build_selector(numeric, categorical, project)
    x_fit = selector.fit_transform(x_train, y_train)
    return x_fit, selector.transform(x_test), y_train, y_test


def _leaky_data(cfg, data):
    """DIAGNOSTIC ONLY. Deliberately wrong: preprocessing, RFE and SMOTE before the split."""
    selected = build_selector(data.numeric, data.categorical, cfg.project).fit_transform(
        data.features, data.target
    )
    smote = build_smote(cfg.seed, cfg.project["imbalance"]["k_neighbors"])
    x_all, y_all = smote.fit_resample(selected, data.target)
    return train_test_split(
        x_all,
        y_all,
        test_size=cfg.project["evaluation"]["test_size"],
        random_state=cfg.seed,
        stratify=y_all,
    )


def pipeline_comparison(cfg, data, best):
    clinical = [c for c in data.features.columns if c not in SCREENING_COLUMNS]
    mode = cfg.project["encoding"]["mode"]
    other = "onehot" if mode == "label" else "label"
    print("pipeline variants", flush=True)
    variants = {
        f"primary ({mode} encoding, train-only fitting)": _variant_data(cfg, data),
        f"{other} encoding": _variant_data(cfg, data, mode=other),
        "exact duplicate rows removed": _variant_data(cfg, data, drop_duplicates=True),
        "without screening tests and Dx columns": _variant_data(cfg, data, clinical),
        "LEAKY diagnostic: SMOTE and RFE before split": _leaky_data(cfg, data),
    }
    rows = []
    for name in MODEL_NAMES:
        for label, (x_train, x_test, y_train, y_test) in variants.items():
            classifier = build_classifier(name, cfg.seed, best).fit(x_train, y_train)
            probability = classifier.predict_proba(x_test)[:, 1]
            rows.append(
                {
                    "model": name,
                    "variant": label,
                    "valid_estimate": not label.startswith("LEAKY"),
                    "n_train": len(y_train),
                    "n_test": len(y_test),
                    "test_positive": int(np.sum(y_test)),
                    **compute_metrics(y_test, probability, cfg.project["evaluation"]["threshold"]),
                }
            )
    reporting.write_table(cfg, "table_14_pipeline_comparison", pd.DataFrame(rows))


def _repeated_fold(cfg, data, number, fit, valid):
    """Scores of one repeated-CV fold for both feature sets."""
    clinical = [c for c in data.features.columns if c not in SCREENING_COLUMNS]
    sets = {"all features": list(data.features.columns), "without screening/Dx": clinical}
    y_fit, y_valid = data.target.iloc[fit], data.target.iloc[valid]
    scores = []
    for label, columns in sets.items():
        numeric = [c for c in data.numeric if c in columns]
        categorical = [c for c in data.categorical if c in columns]
        selector = build_selector(numeric, categorical, cfg.project)
        x_fit = selector.fit_transform(data.features.iloc[fit][columns], y_fit)
        x_valid = selector.transform(data.features.iloc[valid][columns])
        for name in ("logistic_regression", "random_forest", "stacking"):
            classifier = build_classifier(name, cfg.seed, {}).fit(x_fit, y_fit)
            probability = classifier.predict_proba(x_valid)[:, 1]
            scores.append(
                {"features": label, "model": name, **compute_metrics(y_valid, probability)}
            )
    if "schiller" in data.features.columns:
        rule = data.features["schiller"].iloc[valid].fillna(0).to_numpy(float)
        scores.append(
            {
                "features": "Schiller result only",
                "model": "rule (no training)",
                **compute_metrics(y_valid, rule),
            }
        )
    print(f"repeated CV fold {number} done", flush=True)
    return scores


def repeated_cv(cfg, data):
    """Repeated stratified CV with untuned estimators, so no split informs the settings."""
    evaluation = cfg.project["evaluation"]
    splitter = RepeatedStratifiedKFold(
        n_splits=evaluation["cv_folds"],
        n_repeats=evaluation["repeated_cv_repeats"],
        random_state=cfg.seed,
    )
    per_fold = Parallel(n_jobs=jobs_of(cfg.project))(
        delayed(_repeated_fold)(cfg, data, number, fit, valid)
        for number, (fit, valid) in enumerate(splitter.split(data.features, data.target), start=1)
    )
    frame = pd.DataFrame([score for scores in per_fold for score in scores])
    summary = frame.groupby(["features", "model"], sort=False)[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    reporting.write_table(cfg, "table_15_repeated_cv_feature_sets", summary.reset_index())


def train(cfg, n_trials: int | None = None):
    data, summary = audit(cfg)
    evaluation = cfg.project["evaluation"]
    split = split_data(data, evaluation["test_size"], cfg.seed)
    x_train, x_test, y_train, _ = split
    if set(x_train.index) & set(x_test.index):
        raise RuntimeError("Train and test rows overlap")
    folds = prepare_folds(x_train, y_train, data.numeric, data.categorical, cfg.project)
    best = tune_all(cfg, folds, n_trials or cfg.models["tuning"]["n_trials"])
    oof = cross_validate(cfg, folds, best)
    test, fitted = evaluate_test(cfg, data, split, best, oof)
    selection_tables(cfg, data, folds, fitted)
    class_table(cfg, data, split)
    reporting.encoding_table(cfg, data, x_train)
    reporting.write_table(
        cfg, "table_13_paper_vs_recomputed", reporting.paper_comparison(cfg, test)
    )
    reporting.write_table(
        cfg,
        "table_16_paper_value_attainability",
        reporting.attainability_table(
            summary["rows"], summary["rows_without_duplicates"], evaluation["test_size"]
        ),
    )
    pipeline_comparison(cfg, data, best)
    repeated_cv(cfg, data)
    reporting.write_json(
        cfg.dir("artifacts/manifests") / "run_manifest.json",
        {
            "seed": cfg.seed,
            "dataset_sha256": data.checksum,
            "train_row_ids": sorted(int(i) for i in x_train.index),
            "test_row_ids": sorted(int(i) for i in x_test.index),
            "environment": reporting.environment(),
        },
    )
