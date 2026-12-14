import pandas as pd
import pytest

from cervical_cancer_ml.data import (
    audit_dataset,
    download_dataset,
    load_dataset,
    normalize_name,
    normalize_target,
)


def test_names_are_normalized_with_a_reverse_map(dataset):
    assert normalize_name("Smokes (packs/year)") == "smokes_packs_year"
    assert dataset.raw_names["stds_aids"] == "STDs:AIDS"
    assert "biopsy" not in dataset.features


def test_question_marks_become_missing(dataset):
    assert dataset.features["smokes"].isna().sum() == 16


def test_missing_target_column_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"Age": [1, 2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Biopsy"):
        load_dataset(path)


@pytest.mark.parametrize("values", [[0, 2, 1], [0, None, 1], [0, 0, 0]])
def test_invalid_targets_are_rejected(values):
    with pytest.raises(ValueError):
        normalize_target(pd.Series(values))


def test_target_normalization_does_not_change_input():
    raw = pd.Series(["no", "Yes"])
    assert list(normalize_target(raw)) == [0, 1]
    assert list(raw) == ["no", "Yes"]


def test_audit_reports_differences_instead_of_forcing_them(dataset):
    audit = audit_dataset(dataset, expected_rows=668, expected_features=35)
    assert audit["rows"] == 160 and audit["rows_match_paper"] is False
    assert audit["constant_columns"] == ["stds_aids"]
    assert sum(audit["class_counts"].values()) == 160
    assert len(audit["sha256"]) == 64


def test_missing_file_and_insecure_url_are_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "none.csv")
    with pytest.raises(ValueError, match="https"):
        download_dataset("http://example.com/a.zip", tmp_path / "a.csv", "0")
