"""Imputation, encoding and scaling. Everything here is fitted on training rows only."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def build_preprocessor(numeric: list[str], categorical: list[str], mode: str = "label"):
    """Mean imputation + scaling for numeric, mode imputation + encoding for categorical."""
    if mode == "label":
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    elif mode == "onehot":
        encoder = OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)
    else:
        raise ValueError(f"Unknown encoding mode: {mode}")
    number_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]
    )
    category_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encode", encoder),
        ]
    )
    return ColumnTransformer(
        [("numeric", number_steps, numeric), ("categorical", category_steps, categorical)],
        verbose_feature_names_out=False,
    )


def original_variable(transformed: str, columns: list[str]) -> str:
    """Map a transformed feature name (possibly one-hot suffixed) to its source column."""
    if transformed in columns:
        return transformed
    stem = transformed.rsplit("_", 1)[0]
    if stem in columns:
        return stem
    raise KeyError(f"Cannot map transformed feature: {transformed}")
