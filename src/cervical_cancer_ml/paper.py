"""Values reported in the paper. Reference only: none of these is a result of this code."""

from __future__ import annotations

# Table I of the paper (percent).
TABLE_I = {
    "xgboost": {"accuracy": 98.36, "precision": 98.20, "recall": 97.90, "f1": 98.05},
    "gradient_boosting": {"accuracy": 98.36, "precision": 98.10, "recall": 98.00, "f1": 98.05},
    "mlp": {"accuracy": 98.36, "precision": 97.80, "recall": 98.10, "f1": 97.95},
    "decision_tree": {"accuracy": 97.66, "precision": 96.50, "recall": 96.30, "f1": 96.40},
    "svm": {"accuracy": 98.36, "precision": 98.30, "recall": 97.80, "f1": 98.05},
    "stacking": {"accuracy": 99.00, "precision": 98.90, "recall": 98.80, "f1": 98.85},
}
# Legends of Figures 6 and 7 (area, 0-1).
CURVE_AREAS = {
    "xgboost": {"roc_auc": 1.00, "pr_auc": 1.00},
    "gradient_boosting": {"roc_auc": 1.00, "pr_auc": 0.99},
    "mlp": {"roc_auc": 0.98, "pr_auc": 0.97},
    "decision_tree": {"roc_auc": 0.97, "pr_auc": 0.90},
    "svm": {"roc_auc": 0.99, "pr_auc": 0.94},
    "stacking": {"roc_auc": 0.99, "pr_auc": 0.98},
}
