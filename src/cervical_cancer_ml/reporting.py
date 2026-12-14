"""Writers for tables, JSON artifacts and descriptive report tables."""

from __future__ import annotations

import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import attainable, smallest_denominator
from .paper import CURVE_AREAS, TABLE_I

PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "imbalanced-learn",
    "xgboost",
    "optuna",
    "shap",
    "matplotlib",
)


def write_json(path: Path, content) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)

    def plain(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Not JSON serialisable: {type(value)}")

    text = json.dumps(content, indent=2, default=plain) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def write_table(cfg, name: str, table: pd.DataFrame) -> Path:
    path = cfg.dir("tables") / f"{name}.csv"
    table.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")
    return path


def environment() -> dict:
    return {"python": platform.python_version(), **{p: version(p) for p in PACKAGES}}


def audit_tables(cfg, data, audit: dict) -> None:
    dataset = cfg.project["dataset"]
    provenance = {
        "name": dataset["name"],
        "source_url_from_paper": dataset["source_url"],
        "download_url": dataset["download_url"],
        "sha256": audit["sha256"],
        "rows": audit["rows"],
        "features": audit["feature_count"],
        "paper_rows": audit["paper_rows"],
        "paper_features": audit["paper_feature_count"],
        "duplicate_rows": audit["duplicate_rows"],
        "rows_without_duplicates": audit["rows_without_duplicates"],
    }
    write_table(
        cfg,
        "table_01_dataset_provenance",
        pd.DataFrame({"item": provenance.keys(), "value": provenance.values()}),
    )
    features = data.features
    schema = pd.DataFrame(
        {
            "column": features.columns,
            "raw_name": [data.raw_names[c] for c in features.columns],
            "kind": ["numeric" if c in data.numeric else "binary" for c in features.columns],
            "missing": [audit["missing_by_column"][c] for c in features.columns],
            "missing_percent": [100 * features[c].isna().mean() for c in features.columns],
            "distinct_values": [features[c].nunique() for c in features.columns],
        }
    )
    write_table(cfg, "table_02_schema_and_missingness", schema)


def encoding_table(cfg, data, x_train: pd.DataFrame) -> None:
    mode = cfg.project["encoding"]["mode"]
    rows = []
    for column in data.categorical:
        for code, level in enumerate(sorted(x_train[column].dropna().unique())):
            rows.append({"column": column, "raw_value": level, "encoded": code, "mode": mode})
    write_table(cfg, "table_04_encoding_map", pd.DataFrame(rows))


def paper_comparison(cfg, test: pd.DataFrame) -> pd.DataFrame:
    """Paper values beside recomputed test values. Percent for Table I, area for curves."""
    rows = []
    indexed = test.set_index("model")
    for source, scale, note in (
        (TABLE_I, 100.0, "percent; paper Table I"),
        (CURVE_AREAS, 1.0, "area; paper Figures 6-7"),
    ):
        for model, values in source.items():
            for metric, reported in values.items():
                recomputed = float(indexed.loc[model, metric]) * scale
                rows.append(
                    {
                        "model": model,
                        "metric": metric,
                        "paper_value": reported,
                        "recomputed_value": round(recomputed, 4),
                        "split": "stratified 80/20 test",
                        "seed": cfg.seed,
                        "absolute_difference": round(abs(reported - recomputed), 4),
                        "notes": note,
                    }
                )
    return pd.DataFrame(rows)


def attainability_table(n_rows: int, n_unique: int, test_size: float) -> pd.DataFrame:
    """Can each reported accuracy come from a held-out split of this dataset?"""
    rows = []
    for model, values in TABLE_I.items():
        record = {
            "model": model,
            "paper_accuracy_percent": values["accuracy"],
            "smallest_test_size_that_can_give_it": smallest_denominator(values["accuracy"]),
        }
        for label, total in (("all_rows", n_rows), ("without_duplicates", n_unique)):
            test_rows = int(np.ceil(total * test_size))
            record[f"test_rows_{label}"] = test_rows
            record[f"possible_{label}"] = attainable(values["accuracy"], test_rows)
        rows.append(record)
    return pd.DataFrame(rows)
