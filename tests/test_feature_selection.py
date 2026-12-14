from cervical_cancer_ml.feature_selection import build_rfe, ranking_table, selected_names
from cervical_cancer_ml.models import build_selector
from cervical_cancer_ml.tuning import prepare_folds


def test_rfe_selects_exactly_ten_by_configuration():
    assert build_rfe(10, seed=1).n_features_to_select == 10


def test_selection_count_and_ranking(dataset, split, project):
    x_train, _, y_train, _ = split
    selector = build_selector(dataset.numeric, dataset.categorical, project).fit(x_train, y_train)
    assert len(selected_names(selector)) == 6
    table = ranking_table(selector, list(dataset.features.columns))
    assert len(table) == dataset.features.shape[1]
    assert table["selected"].sum() == 6
    assert (table.loc[table["selected"], "rfe_rank"] == 1).all()


def test_each_fold_selects_from_its_own_fit_rows(dataset, split, project):
    x_train, _, y_train, _ = split
    folds = prepare_folds(x_train, y_train, dataset.numeric, dataset.categorical, project)
    assert len(folds) == 3
    valid = [i for f in folds for i in f.valid_ids]
    assert sorted(valid) == sorted(x_train.index)
    for fold in folds:
        assert len(fold.selected) == 6
        assert len(fold.x_fit) + len(fold.x_valid) == len(x_train)
