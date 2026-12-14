"""300-DPI figures with a JSON sidecar recording where each one came from."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .data import sha256_of  # noqa: E402
from .reporting import write_json  # noqa: E402


@dataclass(frozen=True)
class FigureWriter:
    folder: Path
    dpi: int
    context: dict  # dataset_checksum, split_seed, feature_mode, selected_features

    def save(self, fig, name: str, model: str, source: str, filters: str = "none") -> Path:
        png = self.folder / f"{name}.png"
        fig.savefig(png, dpi=self.dpi, bbox_inches="tight")
        fig.savefig(self.folder / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
        plt.close(fig)
        write_json(
            self.folder / f"{name}.json",
            {
                **self.context,
                "model": model,
                "source_artifact": source,
                "filters": filters,
                "output_sha256": sha256_of(png),
            },
        )
        return png


def writer_for(cfg) -> FigureWriter:
    meta_path = cfg.root / "artifacts/metrics/stacking_meta_learner.json"
    manifest_path = cfg.root / "artifacts/manifests/run_manifest.json"
    for path in (meta_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run the 'train' command first.")
    meta = json.loads(meta_path.read_text("utf-8"))
    manifest = json.loads(manifest_path.read_text("utf-8"))
    context = {
        "dataset_checksum": manifest["dataset_sha256"],
        "split_seed": manifest["seed"],
        "feature_mode": cfg.project["encoding"]["mode"],
        "selected_features": meta["selected_features"],
    }
    matplotlib.rcParams.update({"svg.hashsalt": "cervical", "font.size": 10})
    return FigureWriter(cfg.dir("figures"), cfg.project["output"]["dpi"], context)


def workflow(writer, data):
    steps = [
        f"Raw data ({len(data.target)} rows, {data.features.shape[1]} features)",
        "Stratified 80/20 split",
        "TRAINING ONLY: impute, encode, scale",
        "Random-Forest RFE (10 features)",
        "SMOTE (inside each base learner)",
        "Gradient Boosting | Random Forest | XGBoost | SVM",
        "Logistic Regression meta-learner (out-of-fold inputs)",
        "Held-out test evaluation and SHAP",
    ]
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.axis("off")
    height = 1 / len(steps)
    for i, text in enumerate(steps):
        y = 1 - (i + 0.5) * height
        box = {"boxstyle": "round,pad=0.6", "fc": "#eaf2fb", "ec": "#1f4e79"}
        ax.text(0.5, y, text, ha="center", va="center", bbox=box)
        if i:
            ax.annotate(
                "",
                xy=(0.5, y + 0.3 * height),
                xytext=(0.5, y + 0.7 * height),
                arrowprops={"arrowstyle": "->"},
            )
    writer.save(fig, "figure_01_workflow", "all", "configs/project.yaml")


def data_figures(writer, data):
    counts = data.target.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["0 (negative)", "1 (positive)"], counts.to_numpy(), color="#1f77b4")
    ax.bar_label(bars)
    ax.set(ylabel="Rows", title="Biopsy class distribution (full dataset)")
    writer.save(fig, "figure_02_class_distribution", "none", "data/raw")

    missing = (100 * data.features.isna().mean()).sort_values()
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.barh([data.raw_names[c] for c in missing.index], missing.to_numpy(), color="#1f77b4")
    ax.set(xlabel="Missing (%)", title="Missing values by column")
    writer.save(fig, "figure_03_missingness", "none", "data/raw")

    full = data.features.assign(biopsy=data.target)
    corr = full.loc[:, full.nunique() > 1].corr()
    labels = [data.raw_names[c] for c in corr.columns]
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_title("Pearson correlation, pairwise complete (constant columns omitted)")
    fig.colorbar(image, ax=ax, shrink=0.8)
    writer.save(fig, "figure_04_correlation_heatmap", "none", "data/raw")


def selection_and_metrics(writer, cfg):
    source = "tables/table_05_rfe_ranking.csv"
    ranking = pd.read_csv(cfg.root / source).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 9))
    top = ranking["rfe_rank"].max() + 1
    colors = np.where(ranking["selected"], "#d62728", "#9ecae1")
    ax.barh(ranking["transformed_feature"], top - ranking["rfe_rank"], color=colors)
    ax.set(xlabel="Elimination order (longer = kept longer; red = selected)", title="RFE ranking")
    writer.save(fig, "figure_05_rfe_feature_ranking", "stacking", source)

    source = "tables/table_08_test_metrics.csv"
    test = pd.read_csv(cfg.root / source)
    shown = ["precision", "recall", "specificity", "f1", "pr_auc", "balanced_accuracy"]
    fig, ax = plt.subplots(figsize=(11, 5))
    test.set_index("model")[shown].plot.bar(ax=ax, width=0.85)
    title = f"Held-out test (n={test['n_test'].iloc[0]}, positives={test['n_positive'].iloc[0]})"
    ax.set(ylim=(0, 1.25), xlabel="", title=title)
    ax.legend(ncol=6, fontsize=8, loc="upper center")
    writer.save(fig, "figure_06_model_metric_comparison", "all", source)


def curve_figures(writer, cfg):
    source = "artifacts/predictions/test_predictions.csv"
    frame = pd.read_csv(cfg.root / source)
    stacking = frame[frame["model"] == "stacking"]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        stacking["y_true"], stacking["y_pred"], labels=[0, 1], ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title("Stacking, test split, threshold 0.5")
    writer.save(fig, "figure_07_stacking_confusion_matrix", "stacking", source, "split=test")

    roc_fig, roc_ax = plt.subplots(figsize=(6, 5))
    pr_fig, pr_ax = plt.subplots(figsize=(6, 5))
    for name, group in frame.groupby("model", sort=False):
        y, p = group["y_true"], group["probability"]
        width = 2.4 if name == "stacking" else 1.2
        fpr, tpr, _ = roc_curve(y, p)
        roc_ax.plot(fpr, tpr, lw=width, label=f"{name} ({roc_auc_score(y, p):.3f})")
        precision, recall, _ = precision_recall_curve(y, p)
        label = f"{name} ({average_precision_score(y, p):.3f})"
        pr_ax.step(recall, precision, where="post", lw=width, label=label)
    roc_ax.plot([0, 1], [0, 1], "k--", lw=1)
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, test split")
    pr_ax.axhline(stacking["y_true"].mean(), color="k", ls="--", lw=1)
    pr_ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02), title="Precision-recall, test")
    for ax in (roc_ax, pr_ax):
        ax.legend(fontsize=8, title="area")
    writer.save(roc_fig, "figure_08_roc_curves", "all", source, "split=test")
    writer.save(pr_fig, "figure_09_precision_recall_curves", "all", source, "split=test")

    fig, ax = plt.subplots(figsize=(6, 5))
    for name in ("stacking", "random_forest", "xgboost", "logistic_regression"):
        group = frame[frame["model"] == name]
        observed, predicted = calibration_curve(group["y_true"], group["probability"], n_bins=5)
        ax.plot(predicted, observed, marker="o", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed positive fraction",
        title="Calibration, test split (few positives: bins are noisy)",
    )
    ax.legend(fontsize=8)
    writer.save(fig, "figure_10_calibration_curve", "selected models", source, "split=test")


def optuna_figure(writer, cfg):
    source = "tables/table_11_optuna_trials.csv"
    trials = pd.read_csv(cfg.root / source)
    importance = pd.read_csv(cfg.root / "tables/table_17_optuna_param_importance.csv")
    models = list(trials["model"].unique())
    fig, axes = plt.subplots(len(models), 2, figsize=(11, 2.4 * len(models)), squeeze=False)
    for row, name in zip(axes, models, strict=True):
        history = trials[trials["model"] == name]
        row[0].plot(history["trial"], history["value"], ".")
        row[0].plot(history["trial"], history["value"].cummax())
        row[0].set(title=f"{name}: history (line = best so far)", ylabel="CV avg precision")
        own = importance[importance["model"] == name].sort_values("importance")
        row[1].barh(own["parameter"], own["importance"])
        row[1].set_title(f"{name}: parameter importance")
    fig.tight_layout()
    writer.save(fig, "figure_17_optuna_history", "all", source)


def make_figures(cfg, data) -> None:
    writer = writer_for(cfg)
    workflow(writer, data)
    data_figures(writer, data)
    selection_and_metrics(writer, cfg)
    curve_figures(writer, cfg)
    optuna_figure(writer, cfg)


def load_model(cfg, name: str):
    path = cfg.root / "artifacts" / "models" / f"{name}.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"No trained model at {path}. Run the 'train' command first.")
    return joblib.load(path)  # only load artifacts this project produced
