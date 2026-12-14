"""SHAP artifacts, tables and figures for a fitted pipeline."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from . import reporting
from .data import load_dataset, split_data
from .feature_selection import selected_names
from .models import BASE_LEARNERS, MODEL_NAMES
from .plots import load_model, writer_for
from .shap_analysis import (
    Explanation,
    explain,
    global_importance,
    pick_cases,
    select_background,
)
from .tuning import jobs_of

WATERFALLS = {
    "true_positive": "figure_13_shap_waterfall_true_positive",
    "true_negative": "figure_14_shap_waterfall_true_negative",
    "false_positive": "figure_15_shap_waterfall_false_positive",
    "false_negative": "figure_16_shap_waterfall_false_negative",
}
SOURCE = "artifacts/shap/global_shap_values.parquet"


def _original_units(pipeline, matrix: np.ndarray, names: list, numeric: list) -> pd.DataFrame:
    """Undo standardisation so plots show ages and years, not z-scores."""
    frame = pd.DataFrame(matrix, columns=names)
    steps = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
    scaler = steps.named_steps["scale"]
    for index, column in enumerate(numeric):
        if column in frame:
            frame[column] = frame[column] * scaler.scale_[index] + scaler.mean_[index]
    return frame


def _as_shap(explanation: Explanation, shown: pd.DataFrame, rows) -> shap.Explanation:
    return shap.Explanation(
        values=explanation.values[rows],
        base_values=explanation.base[rows],
        data=shown.to_numpy()[rows],
        feature_names=explanation.feature_names,
    )


def _global_figures(writer, name, explanation, shown):
    everything = _as_shap(explanation, shown, slice(None))
    for figure, plot in (
        ("figure_11_shap_summary", shap.plots.beeswarm),
        ("figure_12_shap_bar", shap.plots.bar),
    ):
        plt.figure()
        plot(everything, max_display=len(explanation.feature_names), show=False)
        plt.title(f"{name}: SHAP on the test split ({explanation.output_space})")
        writer.save(plt.gcf(), figure, name, SOURCE, "split=test")


def _waterfalls(writer, name, explanation, shown, cases, probability, row_ids):
    records = []
    for label, figure in WATERFALLS.items():
        position = cases[label]
        title = label.replace("_", " ")
        if position is None:
            fig, ax = plt.subplots(figsize=(7, 3))
            ax.axis("off")
            ax.text(0.5, 0.5, f"No {title} case exists in this test split.", ha="center")
            writer.save(fig, figure, name, SOURCE, f"split=test; {label}: none")
            records.append({"case": label, "available": False})
            continue
        plt.figure()
        shap.plots.waterfall(_as_shap(explanation, shown, position), max_display=11, show=False)
        plt.title(f"{title}: predicted probability {probability[position]:.3f}")
        writer.save(plt.gcf(), figure, name, SOURCE, f"split=test; row_id={int(row_ids[position])}")
        records.append(
            {
                "case": label,
                "available": True,
                "row_id": int(row_ids[position]),
                "probability": float(probability[position]),
                "base_value": float(explanation.base[position]),
                "contributions": dict(
                    zip(
                        explanation.feature_names,
                        map(float, explanation.values[position]),
                        strict=True,
                    )
                ),
                "feature_values": {k: float(v) for k, v in shown.iloc[position].items()},
            }
        )
    return records


def _dependence_figure(writer, name, explanation, shown, top):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, feature in zip(axes.ravel(), top, strict=False):
        column = explanation.feature_names.index(feature)
        ax.scatter(shown[feature], explanation.values[:, column], s=14, alpha=0.6)
        ax.axhline(0, color="k", lw=0.8)
        ax.set(xlabel=feature, ylabel="SHAP value")
    fig.suptitle(f"{name}: SHAP dependence, four most influential features (test split)")
    fig.tight_layout()
    writer.save(fig, "figure_18_shap_dependence", name, SOURCE, "split=test")


def _direction_table(explanation, shown) -> pd.DataFrame:
    rows = []
    for index, feature in enumerate(explanation.feature_names):
        values, contributions = shown[feature], explanation.values[:, index]
        high = (values > values.median()).to_numpy()
        varies = values.nunique() > 1 and contributions.std() > 0
        rows.append(
            {
                "feature": feature,
                "spearman_value_vs_shap": (
                    values.rank().corr(pd.Series(contributions).rank()) if varies else np.nan
                ),
                "mean_shap_above_median_value": (
                    contributions[high].mean() if high.any() else np.nan
                ),
                "mean_shap_at_or_below_median_value": contributions[~high].mean(),
                "note": "model association on encoded features; not a causal effect",
            }
        )
    return pd.DataFrame(rows)


def _global_table(cfg, ranking, names, train_matrix, test_matrix, positions):
    """Stacking ranking beside TreeExplainer rankings of the tree base learners."""
    table = pd.DataFrame(
        {
            "feature": ranking.index,
            "stacking_mean_abs_shap_probability": ranking.to_numpy(),
        }
    )
    for base in (b for b in BASE_LEARNERS if b != "svm"):
        model = load_model(cfg, base).named_steps["classifier"].named_steps["model"]
        explanation = explain(base, model, train_matrix[positions], test_matrix, names)
        importance = global_importance(explanation)
        table[f"{base}_mean_abs_shap_{explanation.output_space}"] = importance.reindex(
            table["feature"]
        ).to_numpy()
    reporting.write_table(cfg, "table_12_shap_global_importance", table)


def run_explanations(cfg, name: str = "stacking") -> None:
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {name}. Choose from {MODEL_NAMES}")
    data = load_dataset(cfg.data_path)
    x_train, x_test, _, y_test = split_data(data, cfg.project["evaluation"]["test_size"], cfg.seed)
    pipeline = load_model(cfg, name)
    names = selected_names(pipeline)
    selector = pipeline[:-1]  # preprocessing and RFE
    train_matrix, test_matrix = selector.transform(x_train), selector.transform(x_test)
    positions = select_background(
        train_matrix, cfg.project["interpretability"]["background_size"], cfg.seed
    )
    classifier = pipeline.named_steps["classifier"]
    model = classifier if name == "stacking" else classifier.named_steps["model"]
    print(f"computing SHAP for {name}", flush=True)
    explanation = explain(
        name, model, train_matrix[positions], test_matrix, names, jobs_of(cfg.project)
    )
    shown = _original_units(pipeline, test_matrix, names, data.numeric)
    probability = model.predict_proba(test_matrix)[:, 1]
    folder = cfg.dir("artifacts/shap")
    long = pd.DataFrame(
        {
            "row_id": np.repeat(x_test.index.to_numpy(), len(names)),
            "feature": names * len(x_test),
            "shap_value": explanation.values.ravel(),
            "feature_value": shown.to_numpy().ravel(),
            "model": name,
            "output_space": explanation.output_space,
        }
    )
    suffix = "" if name == "stacking" else f"_{name}"
    long.to_parquet(folder / f"global_shap_values{suffix}.parquet", index=False)
    if name != "stacking":
        return
    writer = writer_for(cfg)
    ranking = global_importance(explanation)
    _global_figures(writer, name, explanation, shown)
    cases = pick_cases(y_test, probability, cfg.project["evaluation"]["threshold"])
    records = _waterfalls(
        writer, name, explanation, shown, cases, probability, x_test.index.to_numpy()
    )
    _dependence_figure(writer, name, explanation, shown, list(ranking.index[:4]))
    reporting.write_json(
        folder / "local_explanations.json",
        {
            "model": name,
            "split": "test",
            "seed": cfg.seed,
            "output_space": explanation.output_space,
            "explainer": "shap.ExactExplainer on the positive-class probability",
            "background_source": "training split only",
            "background_row_ids": [int(i) for i in x_train.index[positions]],
            "feature_names": names,
            "cases": records,
        },
    )
    reporting.write_table(
        cfg, "table_18_shap_feature_direction", _direction_table(explanation, shown)
    )
    _global_table(cfg, ranking, names, train_matrix, test_matrix, positions)
