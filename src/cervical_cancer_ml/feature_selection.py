"""Random-Forest recursive feature elimination."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

from .preprocessing import original_variable


def build_rfe(n_features: int, seed: int, n_estimators: int = 300) -> RFE:
    estimator = RandomForestClassifier(
        n_estimators=n_estimators, random_state=seed, class_weight="balanced", n_jobs=-1
    )
    return RFE(estimator=estimator, n_features_to_select=n_features, step=1)


def selected_names(pipeline) -> list[str]:
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    return [str(n) for n in names[pipeline.named_steps["rfe"].support_]]


def ranking_table(pipeline, columns: list[str]) -> pd.DataFrame:
    """RFE rank of every transformed feature (1 = selected)."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    rfe = pipeline.named_steps["rfe"]
    importance = dict(zip(names[rfe.support_], rfe.estimator_.feature_importances_, strict=True))
    table = pd.DataFrame(
        {
            "transformed_feature": names,
            "original_variable": [original_variable(n, columns) for n in names],
            "rfe_rank": rfe.ranking_,
            "selected": rfe.support_,
            "final_forest_importance": [importance.get(n) for n in names],
        }
    )
    return table.sort_values(
        ["rfe_rank", "final_forest_importance"], ascending=[True, False]
    ).reset_index(drop=True)
