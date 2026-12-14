import numpy as np
import pytest

from cervical_cancer_ml.preprocessing import build_preprocessor, original_variable


def fit(dataset, frame, mode="label"):
    return build_preprocessor(dataset.numeric, dataset.categorical, mode).fit(frame)


def test_missing_values_are_imputed(dataset, split):
    x_train, x_test, *_ = split
    step = fit(dataset, x_train)
    assert not np.isnan(step.transform(x_test)).any()


def test_statistics_come_from_training_rows_only(dataset, split):
    x_train, x_test, *_ = split
    step = fit(dataset, x_train)
    means = step.named_transformers_["numeric"].named_steps["impute"].statistics_
    np.testing.assert_allclose(means, x_train[dataset.numeric].mean().to_numpy())
    before = step.transform(x_train)
    step.transform(x_test.assign(age=10_000))
    np.testing.assert_array_equal(before, step.transform(x_train))


def test_label_and_onehot_agree_except_for_constant_columns(dataset, split):
    x_train, x_test, *_ = split
    label = fit(dataset, x_train).transform(x_test)
    onehot = fit(dataset, x_train, "onehot").transform(x_test)
    varying = x_train.nunique().reindex(dataset.numeric + dataset.categorical).to_numpy() > 1
    np.testing.assert_allclose(label[:, varying], onehot[:, varying])
    # A constant column carries no information: code 0 as a label, 1 as a one-hot indicator.
    assert (~varying).sum() == 1
    assert np.all(label[:, ~varying] == 0) and np.all(onehot[:, ~varying] == 1)


def test_transformed_names_map_back(dataset, split):
    step = fit(dataset, split[0], "onehot")
    columns = list(dataset.features.columns)
    mapped = {original_variable(n, columns) for n in step.get_feature_names_out()}
    assert mapped == set(columns)
    with pytest.raises(KeyError):
        original_variable("unknown_thing", columns)


def test_unknown_mode_is_rejected(dataset):
    with pytest.raises(ValueError):
        build_preprocessor(dataset.numeric, dataset.categorical, "target")
