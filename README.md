# Cervical Cancer Risk Stratification: Stacking Ensemble with SHAP

Code for the study *Advancing Cervical Cancer Risk Stratification via Ensemble Learning Models
Integrated with SHAP-Based Interpretability Methods* by Abdullah Al Rakin, Kazi Shaharair Sharif,
Mohammad Navid Nayyem, Md Azad Hossain Raju, Rudmila Arafin and Md Zakir Hossain.

Repository maintained by Md Zakir Hossain.

> This repository is for academic research only. It has not been clinically validated and must not
> be used to diagnose cancer, determine screening eligibility, or guide patient treatment.

## Status

Code and tests are in place. Result tables and figures are not yet committed. Values printed in the
article have not been confirmed by this code.

## Method

- Mean imputation (numeric), mode imputation (categorical), encoding, `StandardScaler`
- Random-forest recursive feature elimination, top 10 features
- SMOTE on training rows only
- Stacking of gradient boosting, random forest, XGBoost and SVM, with a logistic-regression
  meta-learner
- Baselines: logistic regression, decision tree, MLP, SVM, random forest, gradient boosting, XGBoost
- Optuna tuning; SHAP global and local explanations (associations, not causes)
- ROC, precision-recall, calibration and confusion matrices; sensitivity and specificity

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Run

```bash
python -m cervical_cancer_ml.cli download
python -m cervical_cancer_ml.cli validate
python -m cervical_cancer_ml.cli train --config configs/models.yaml
python -m cervical_cancer_ml.cli explain --model stacking
python -m cervical_cancer_ml.cli figures
pytest
```

Training is CPU-bound and slow. Set `compute.jobs` in `configs/project.yaml` to suit the machine.

## Data

The file is not redistributed here. `download` fetches it from the UCI Machine Learning Repository
and verifies its SHA-256. It is byte-identical to the Kaggle file the article cites.

| Property | Value |
|---|---|
| Rows | 858 |
| Features | 35, plus the `Biopsy` target |
| Positive / negative | 55 / 803 |
| Duplicate rows | 23 |

Points to weigh before reading any result:

- The article reports 668 instances; the file has 858 rows (835 after removing duplicates).
- `Schiller`, `Hinselmann` and `Citology` are screening test results, not risk factors.
- With 55 positive cases, test-set estimates are very uncertain.

## Implementation choices

- Feature elimination is fitted once on the training set and reused, including by the stacking
  model's internal cross-validation.
- The SVM uses `CalibratedClassifierCV` to produce probabilities.

## Licence

MIT for the code (see `LICENSE`). The article and the dataset are not covered.
