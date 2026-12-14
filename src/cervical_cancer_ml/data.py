"""Dataset download, loading, validation and audit."""

from __future__ import annotations

import hashlib
import io
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "biopsy"
# Count and duration variables. Every other feature is a 0/1 indicator.
NUMERIC_COLUMNS = (
    "age",
    "number_of_sexual_partners",
    "first_sexual_intercourse",
    "num_of_pregnancies",
    "smokes_years",
    "smokes_packs_year",
    "hormonal_contraceptives_years",
    "iud_years",
    "stds_number",
    "stds_number_of_diagnosis",
    "stds_time_since_first_diagnosis",
    "stds_time_since_last_diagnosis",
)
# Diagnostic test results and prior diagnoses, not behavioural/demographic risk factors.
SCREENING_COLUMNS = ("hinselmann", "schiller", "citology", "dx_cancer", "dx_cin", "dx_hpv", "dx")
IDENTIFIER_PATTERN = re.compile(r"(^|_)(id|patient|mrn|identifier)($|_)")


@dataclass(frozen=True)
class Dataset:
    features: pd.DataFrame
    target: pd.Series
    raw_names: dict  # normalized -> original column name
    checksum: str

    @property
    def numeric(self) -> list[str]:
        return [c for c in self.features.columns if c in NUMERIC_COLUMNS]

    @property
    def categorical(self) -> list[str]:
        return [c for c in self.features.columns if c not in NUMERIC_COLUMNS]


def normalize_name(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower()).strip("_")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize_target(values: pd.Series) -> pd.Series:
    """Return a new 0/1 series; the input is left unchanged."""
    mapping = {"0": 0, "1": 1, "0.0": 0, "1.0": 1, "no": 0, "yes": 1, "false": 0, "true": 1}
    mapped = values.astype(str).str.strip().str.lower().map(mapping)
    if mapped.isna().any():
        bad = sorted(set(values[mapped.isna()].astype(str)))[:5]
        raise ValueError(f"Target has missing or non-binary values: {bad}")
    if mapped.nunique() != 2:
        raise ValueError("Target must contain both classes")
    return mapped.astype(int)


def read_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. Run the 'download' command.")
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, na_values="?")
    return pd.read_csv(path, na_values="?")


def load_dataset(path: Path) -> Dataset:
    frame = read_table(path)
    names = [normalize_name(c) for c in frame.columns]
    if len(set(names)) != len(names):
        raise ValueError("Column names collide after normalization")
    raw_names = dict(zip(names, map(str, frame.columns), strict=True))
    frame = frame.set_axis(names, axis=1)
    if TARGET not in frame.columns:
        raise ValueError("Required target column 'Biopsy' is missing")
    target = normalize_target(frame[TARGET]).rename(TARGET)
    features = frame.drop(columns=[TARGET]).apply(pd.to_numeric, errors="raise")
    return Dataset(features, target, raw_names, sha256_of(path))


def audit_dataset(data: Dataset, expected_rows: int, expected_features: int) -> dict:
    features, target = data.features, data.target
    full = features.assign(**{TARGET: target})
    counts = {int(k): int(v) for k, v in target.value_counts().sort_index().items()}
    return {
        "sha256": data.checksum,
        "rows": int(len(full)),
        "feature_count": int(features.shape[1]),
        "paper_rows": expected_rows,
        "paper_feature_count": expected_features,
        "rows_match_paper": len(full) == expected_rows,
        "features_match_paper": features.shape[1] == expected_features,
        "duplicate_rows": int(full.duplicated().sum()),
        "rows_without_duplicates": int(len(full.drop_duplicates())),
        "class_counts": counts,
        "imbalance_ratio": counts.get(0, 0) / max(counts.get(1, 0), 1),
        "numeric_columns": data.numeric,
        "categorical_columns": data.categorical,
        "constant_columns": [c for c in features if features[c].nunique(dropna=True) <= 1],
        "identifier_columns": [c for c in features if IDENTIFIER_PATTERN.search(c)],
        "missing_fraction_overall": float(features.isna().mean().mean()),
        "missing_by_column": {c: int(features[c].isna().sum()) for c in features},
        "excluded_rows": 0,
        "raw_to_normalized": {raw: name for name, raw in data.raw_names.items()},
    }


def split_data(data: Dataset, test_size: float, seed: int):
    """Stratified split. The index is the zero-based source row number."""
    return train_test_split(
        data.features, data.target, test_size=test_size, random_state=seed, stratify=data.target
    )


def download_dataset(url: str, destination: Path, expected_sha256: str) -> Path:
    if not url.startswith("https://"):
        raise ValueError("Only https downloads are allowed")
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - https checked
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    members = [m for m in archive.namelist() if m.lower().endswith(".csv")]
    if len(members) != 1:
        raise ValueError(f"Expected one CSV in the archive, found {members}")
    payload = archive.read(members[0])
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"Checksum mismatch: expected {expected_sha256}, got {digest}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return destination
