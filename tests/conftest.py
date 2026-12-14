"""Offline synthetic fixtures. No real patient data is used in tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def make_frame(rows: int = 160, seed: int = 0) -> pd.DataFrame:
    """Synthetic table using the real column style, with '?' for missing values."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "Age": rng.integers(15, 60, rows),
            "Number of sexual partners": rng.integers(1, 6, rows),
            "First sexual intercourse": rng.integers(13, 30, rows),
            "Num of pregnancies": rng.integers(0, 6, rows),
            "Smokes": rng.integers(0, 2, rows),
            "Smokes (years)": rng.random(rows) * 10,
            "Hormonal Contraceptives": rng.integers(0, 2, rows),
            "Hormonal Contraceptives (years)": rng.random(rows) * 8,
            "IUD": rng.integers(0, 2, rows),
            "STDs": rng.integers(0, 2, rows),
            "STDs:AIDS": np.zeros(rows, dtype=int),
            "Dx": rng.integers(0, 2, rows),
            "Hinselmann": rng.integers(0, 2, rows),
            "Schiller": rng.integers(0, 2, rows),
            "Citology": rng.integers(0, 2, rows),
        }
    )
    signal = frame["Schiller"] * 2.5 + frame["Hinselmann"] + rng.normal(0, 0.8, rows)
    frame["Biopsy"] = (signal > np.quantile(signal, 0.8)).astype(int)
    frame = frame.astype(object)
    for column in ("Number of sexual partners", "Smokes", "Hormonal Contraceptives (years)"):
        frame.loc[rng.choice(rows, rows // 10, replace=False), column] = "?"
    return frame


@pytest.fixture(scope="session")
def project() -> dict:
    settings = yaml.safe_load((ROOT / "configs/project.yaml").read_text("utf-8"))
    settings["evaluation"].update(cv_folds=3, bootstrap_resamples=50, repeated_cv_repeats=1)
    settings["feature_selection"].update(n_estimators=20, n_features_to_select=6)
    settings["interpretability"]["background_size"] = 15
    settings["output"]["dpi"] = 60
    settings["compute"]["jobs"] = 1
    return settings


@pytest.fixture(scope="session")
def csv_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("data") / "fixture.csv"
    make_frame().to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def dataset(csv_path):
    from cervical_cancer_ml.data import load_dataset

    return load_dataset(csv_path)


@pytest.fixture(scope="session")
def split(dataset):
    from cervical_cancer_ml.data import split_data

    return split_data(dataset, 0.2, 42)
