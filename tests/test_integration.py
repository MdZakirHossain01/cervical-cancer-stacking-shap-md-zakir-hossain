"""Offline end-to-end run of the CLI on the synthetic fixture."""

import json

import pandas as pd
import pytest
import yaml
from conftest import ROOT, make_frame

from cervical_cancer_ml import cli


@pytest.fixture(scope="module")
def workspace(tmp_path_factory, project):
    root = tmp_path_factory.mktemp("project")
    (root / "configs").mkdir()
    (root / "data/raw").mkdir(parents=True)
    spaces = yaml.safe_load((ROOT / "configs/models.yaml").read_text("utf-8"))
    for name in ("random_forest", "gradient_boosting", "xgboost"):
        spaces["search_spaces"][name]["n_estimators"] = {"type": "int", "low": 10, "high": 20}
    (root / "configs/models.yaml").write_text(yaml.safe_dump(spaces), encoding="utf-8")
    settings = {**project, "dataset": {**project["dataset"], "path": "data/raw/fixture.csv"}}
    (root / "configs/project.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    make_frame().to_csv(root / "data/raw/fixture.csv", index=False)
    return root


def test_commands_run_end_to_end(workspace):
    base = ["--root", str(workspace)]
    assert cli.main([*base, "validate"]) == 0
    assert cli.main([*base, "train", "--trials", "2"]) == 0
    assert cli.main([*base, "explain", "--model", "stacking"]) == 0
    assert cli.main([*base, "explain", "--model", "xgboost"]) == 0
    assert cli.main([*base, "figures"]) == 0

    assert len(list((workspace / "tables").glob("table_*.csv"))) == 19
    figures = sorted(p.stem for p in (workspace / "figures").glob("*.png"))
    assert len(figures) == 18
    for stem in figures:
        meta = json.loads((workspace / f"figures/{stem}.json").read_text("utf-8"))
        assert {
            "dataset_checksum",
            "model",
            "split_seed",
            "feature_mode",
            "selected_features",
            "source_artifact",
            "output_sha256",
        } <= set(meta)

    predictions = pd.read_csv(workspace / "artifacts/predictions/test_predictions.csv")
    manifest = json.loads((workspace / "artifacts/manifests/run_manifest.json").read_text("utf-8"))
    assert set(predictions["row_id"]) == set(manifest["test_row_ids"])
    assert not set(manifest["train_row_ids"]) & set(manifest["test_row_ids"])

    shap_values = pd.read_parquet(workspace / "artifacts/shap/global_shap_values.parquet")
    assert set(shap_values["row_id"]) == set(manifest["test_row_ids"])
    local = json.loads((workspace / "artifacts/shap/local_explanations.json").read_text("utf-8"))
    assert set(local["background_row_ids"]) <= set(manifest["train_row_ids"])


def test_errors_are_reported_not_raised(tmp_path, workspace, capsys):
    assert cli.main(["--root", str(tmp_path), "validate"]) == 1
    assert cli.main(["--root", str(workspace), "explain", "--model", "nope"]) == 1
    assert "error:" in capsys.readouterr().err
