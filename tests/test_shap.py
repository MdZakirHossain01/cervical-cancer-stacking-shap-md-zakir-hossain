import numpy as np
import pytest

from cervical_cancer_ml.models import build_classifier, build_estimator, build_selector
from cervical_cancer_ml.shap_analysis import (
    explain,
    global_importance,
    pick_cases,
    select_background,
)


@pytest.fixture(scope="module")
def matrices(dataset, split, project):
    x_train, x_test, y_train, _ = split
    selector = build_selector(dataset.numeric, dataset.categorical, project)
    train = selector.fit_transform(x_train, y_train)
    names = list(selector.named_steps["preprocess"].get_feature_names_out())
    names = [n for n, keep in zip(names, selector.named_steps["rfe"].support_, strict=True) if keep]
    return train, selector.transform(x_test)[:8], y_train.to_numpy(), names


@pytest.mark.parametrize(
    "name", ["random_forest", "gradient_boosting", "xgboost", "logistic_regression", "stacking"]
)
def test_shap_shape_names_and_additivity(matrices, name):
    train, test, y, names = matrices
    if name == "stacking":
        model = build_classifier(name, 1, {}).fit(train, y)
    else:
        model = build_estimator(name, 1).fit(train, y)
    result = explain(name, model, train[select_background(train, 15, 1)], test, names)
    assert result.values.shape == (8, 6) and result.feature_names == names
    total = result.base + result.values.sum(axis=1)
    if result.output_space == "probability":
        expected = model.predict_proba(test)[:, 1]
    elif name == "xgboost":
        expected = model.predict(test, output_margin=True)
    else:
        expected = model.decision_function(test)
    np.testing.assert_allclose(total, np.ravel(expected), atol=1e-4)
    assert list(global_importance(result).index) != []


def test_background_is_deterministic_and_bounded(matrices):
    train = matrices[0]
    first = select_background(train, 15, 3)
    np.testing.assert_array_equal(first, select_background(train, 15, 3))
    assert first.max() < len(train)


def test_representative_cases_report_absent_outcomes():
    cases = pick_cases([1, 0, 0], [0.9, 0.1, 0.2])
    assert cases["true_positive"] == 0 and cases["true_negative"] is not None
    assert cases["false_positive"] is None and cases["false_negative"] is None
