import joblib
import numpy as np
import pytest
from imblearn.over_sampling import SMOTE

from cervical_cancer_ml.models import (
    BASE_LEARNERS,
    MODEL_NAMES,
    build_classifier,
    build_estimator,
    build_models,
    build_pipeline,
)


def test_all_eight_models_are_built():
    assert set(build_models(42)) == set(MODEL_NAMES) and len(MODEL_NAMES) == 8
    with pytest.raises(ValueError):
        build_estimator("naive_bayes", 1)


def test_stacking_composition():
    stack = build_classifier("stacking", 42, {})
    assert tuple(name for name, _ in stack.estimators) == BASE_LEARNERS
    assert type(stack.final_estimator).__name__ == "LogisticRegression"
    assert stack.cv.n_splits == 5
    assert all("smote" in pipe.named_steps for _, pipe in stack.estimators)


def test_smote_sees_training_rows_only(dataset, split, project, monkeypatch):
    x_train, x_test, y_train, _ = split
    seen = []
    original = SMOTE.fit_resample

    def spy(self, x, y):
        seen.append(len(y))
        return original(self, x, y)

    monkeypatch.setattr(SMOTE, "fit_resample", spy)
    args = (dataset.numeric, dataset.categorical, project, {})
    model = build_pipeline("decision_tree", *args).fit(x_train, y_train)
    assert seen == [len(y_train)]
    model.predict_proba(x_test)
    assert seen == [len(y_train)], "prediction must never resample"


def test_stacking_meta_features_are_out_of_fold(dataset, split, project):
    x_train, _, y_train, _ = split
    model = build_pipeline("stacking", dataset.numeric, dataset.categorical, project, {})
    model.fit(x_train, y_train)
    stack = model.named_steps["classifier"]
    matrix = model[:-1].transform(x_train)
    y = y_train.to_numpy()
    out_of_fold = np.zeros(len(y))
    name, pipe = stack.estimators[0]
    for fit, valid in stack.cv.split(matrix, y):
        out_of_fold[valid] = pipe.fit(matrix[fit], y[fit]).predict_proba(matrix[valid])[:, 1]
    refit = stack.named_estimators_[name].predict_proba(matrix)[:, 1]
    assert not np.allclose(out_of_fold, refit)
    assert stack.final_estimator_.coef_.shape == (1, len(BASE_LEARNERS))


def test_pipeline_survives_serialization(dataset, split, project, tmp_path):
    x_train, x_test, y_train, _ = split
    model = build_pipeline("stacking", dataset.numeric, dataset.categorical, project, {})
    model.fit(x_train, y_train)
    joblib.dump(model, tmp_path / "model.joblib")
    reloaded = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_allclose(model.predict_proba(x_test), reloaded.predict_proba(x_test))
