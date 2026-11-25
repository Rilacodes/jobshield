import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src import features as F
from src import interpret as I
from src import models as M
from tests.test_features import synthetic


@pytest.fixture(scope="module")
def setup():
    p = F.prepare(synthetic(n=300), "fraudulent", 1, F.PrepOptions(tfidf_min_df=2, min_category_count=5))
    lasso = M.lasso_logistic(1.0).fit(p.X_train, p.y_train)
    return p, lasso


def test_groups_cover_every_column_once(setup):
    p, _ = setup
    groups = I.feature_groups(p)
    covered = np.concatenate([np.arange(g.start, g.end) for g in groups])
    assert sorted(covered) == list(range(p.n_features))
    labels = [g.label for g in groups]
    assert "no company profile" in labels and "industry" in labels and "all words (TF-IDF)" in labels
    assert next(g for g in groups if g.label == "all words (TF-IDF)").end - \
        next(g for g in groups if g.label == "all words (TF-IDF)").start == p.group_sizes["Words (TF-IDF)"]


def test_scramble_only_touches_the_group():
    X = sparse.csr_matrix(np.arange(12, dtype=float).reshape(4, 3))
    g = I.Group("middle", 1, 2, "signal")
    out = I._scramble(X, g, np.array([3, 2, 1, 0])).toarray()
    assert np.array_equal(out[:, [0, 2]], X.toarray()[:, [0, 2]])
    assert np.array_equal(out[:, 1], X.toarray()[::-1, 1])


def test_permutation_importance_finds_the_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2))
    y = (X[:, 0] > 0.5).astype(int)                 # only column 0 matters
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression().fit(X, y)
    groups = [I.Group("useful", 0, 1, "signal"), I.Group("noise", 1, 2, "signal")]
    imp = I.permutation_importance(model, X, y, groups, n_repeats=3).set_index("information")
    assert imp.loc["useful", "AUC drop"] > 0.2
    assert abs(imp.loc["noise", "AUC drop"]) < 0.02


def test_column_sd_matches_numpy():
    rng = np.random.default_rng(1)
    dense = rng.random((50, 4)) * (rng.random((50, 4)) > 0.6)
    assert np.allclose(I.column_sd(sparse.csr_matrix(dense)), dense.std(axis=0))


def test_lasso_weights_are_standardized_and_signed(setup):
    p, lasso = setup
    w = I.lasso_weights(lasso, p.feature_names, p.X_train)
    assert len(w) == np.count_nonzero(lasso.coef_)
    assert list(w["effect"].abs()) == sorted(w["effect"].abs(), reverse=True)
    assert set(w["pushes toward"]) <= {"scam", "real"}
    assert set(w["kind"]) <= {"word", "category", "red flag / signal"}


def test_bootstrap_selection_shares(setup):
    p, _ = setup
    boot = I.bootstrap_lasso(p.X_train, p.y_train, 1.0, p.feature_names, n_boot=4, groups=p.train_groups)
    assert boot["selected in"].between(0, 1).all()
    assert boot["selected in"].iloc[0] == boot["selected in"].max()
    assert (boot["5th pct"] <= boot["95th pct"]).all()


def test_feature_kind():
    assert I.feature_kind("word: cash") == "word"
    assert I.feature_kind("industry = Oil & Energy") == "category"
    assert I.feature_kind("no company logo") == "red flag / signal"
