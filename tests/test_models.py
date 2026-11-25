import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src import features as F
from src import models as M
from tests.test_features import synthetic


@pytest.fixture(scope="module")
def prepared():
    return F.prepare(synthetic(n=300), "fraudulent", 1, F.PrepOptions(tfidf_min_df=2, min_category_count=5))


def test_lasso_is_l1_on_any_sklearn_version():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no deprecation warnings on this scikit-learn
        m = M.lasso_logistic(0.5)
    assert isinstance(m, LogisticRegression)
    assert m.solver == "liblinear" and m.class_weight == "balanced"
    assert getattr(m, "penalty", None) == "l1" or getattr(m, "l1_ratio", None) == 1.0


@pytest.mark.parametrize("name", M.available_models())
def test_every_model_tunes_and_predicts(prepared, name):
    t = M.tune(name, prepared.X_train, prepared.y_train, mode="Quick", n_folds=3)
    assert 0.5 < t.cv_auc <= 1.0          # the synthetic scams are easy to spot
    assert t.cv_results["best"].sum() >= 1
    assert set(M.SPECS[name].grids["Quick"]) <= set(t.best_params)
    proba = t.model.predict_proba(prepared.X_test)[:, 1]
    assert proba.shape == (len(prepared.y_test),)
    assert np.all((proba >= 0) & (proba <= 1))


def test_lasso_keeps_fewer_features_with_a_stronger_penalty(prepared):
    path = M.lasso_path(prepared.X_train, prepared.y_train, [0.01, 0.1, 1.0, 10.0])
    kept = path["features kept"].tolist()
    # The overall trend: the strongest penalty keeps fewer features than the weakest.
    # (Not strictly step by step: a feature can leave and re-enter along the LASSO path.)
    assert kept[0] < kept[-1]
    assert min(kept) > 0


def test_comparison_table_sorted_by_cv_auc(prepared):
    names = ["LASSO logistic regression", "Neural network"]
    trained = {n: M.tune(n, prepared.X_train, prepared.y_train) for n in names}
    table = M.comparison_table(trained)
    assert list(table["CV AUC"]) == sorted(table["CV AUC"], reverse=True)
    assert set(table["model"]) == set(names)


def test_every_knob_in_a_grid_is_explained():
    for spec in M.SPECS.values():
        for grid in spec.grids.values():
            assert set(grid) <= set(spec.knobs), spec.name


def test_grouped_cv_keeps_copies_in_one_fold():
    groups = np.repeat(np.arange(60), 5)          # 60 groups of 5 copies
    y = (np.arange(300) < 75).astype(int)         # first 15 groups are "scams"
    cv = M.cv_splitter(3, groups)
    for train, test in cv.split(np.zeros((300, 1)), y, groups):
        assert set(groups[train]).isdisjoint(groups[test])


def test_tune_accepts_groups(prepared):
    t = M.tune("LASSO logistic regression", prepared.X_train, prepared.y_train,
               groups=prepared.train_groups)
    assert 0.5 < t.cv_auc <= 1.0


def test_xgboost_available_treats_load_errors_as_missing(monkeypatch):
    """A broken xgboost install (e.g. missing libomp on a Mac) must not crash the app."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "xgboost":
            raise OSError("Library not loaded: @rpath/libomp.dylib")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert M.xgboost_available() is False
    assert "Gradient boosting (XGBoost)" not in M.available_models()
