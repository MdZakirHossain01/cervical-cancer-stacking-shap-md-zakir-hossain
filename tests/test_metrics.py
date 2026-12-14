import math

import pytest

from cervical_cancer_ml.evaluation import (
    attainable,
    best_f1_threshold,
    bootstrap_intervals,
    compute_metrics,
    counts,
    smallest_denominator,
    specificity,
)

Y = [0, 0, 0, 0, 1, 1]
P = [0.1, 0.2, 0.3, 0.9, 0.8, 0.4]


def test_metrics_match_hand_calculation():
    m = compute_metrics(Y, P)
    assert counts(Y, [int(p >= 0.5) for p in P]) == {"tn": 3, "fp": 1, "fn": 1, "tp": 1}
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["precision"] == m["recall"] == m["f1"] == 0.5
    assert m["specificity"] == 0.75
    assert m["balanced_accuracy"] == 0.625
    assert m["roc_auc"] == 0.75
    assert m["pr_auc"] == pytest.approx(0.5 * 0.5 + 0.5 * 2 / 3)
    assert m["brier"] == pytest.approx((0.01 + 0.04 + 0.09 + 0.81 + 0.04 + 0.36) / 6)


def test_single_class_edge_cases():
    assert math.isnan(specificity([1, 1], [1, 1]))
    assert math.isnan(compute_metrics([1, 1], [0.9, 0.8])["roc_auc"])


def test_threshold_and_intervals():
    assert best_f1_threshold(Y, P) == 0.4
    intervals = bootstrap_intervals(Y, P, 0.5, resamples=100, seed=1)
    low, high = intervals["accuracy"]
    assert 0 <= low <= high <= 1
    assert intervals == bootstrap_intervals(Y, P, 0.5, resamples=100, seed=1)


def test_reported_value_attainability():
    assert attainable(98.36, 61) and smallest_denominator(98.36) == 61
    assert smallest_denominator(99.00) == 100
    assert not attainable(99.00, 172)
