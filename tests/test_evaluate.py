import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src import evaluate as E


Y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
P = np.array([0.9, 0.6, 0.2, 0.7, 0.3, 0.1, 0.1, 0.05, 0.05, 0.01])


def test_counts_at_a_cutoff():
    r = E.at_cutoff(Y, P, 0.5)
    assert (r.tp, r.fn, r.fp, r.tn) == (2, 1, 1, 6)
    assert r.recall == pytest.approx(2 / 3)
    assert r.precision == pytest.approx(2 / 3)
    assert r.f1 == pytest.approx(2 / 3)
    assert r.accuracy == pytest.approx(0.8)
    assert r.flagged == 3
    assert r.cost(2000, 100) == 1 * 2000 + 1 * 100


def test_cutoff_is_inclusive():
    assert E.at_cutoff(Y, P, 0.6).tp == 2  # 0.6 >= 0.6 is flagged


def test_nothing_flagged_has_zero_precision_not_an_error():
    r = E.at_cutoff(Y, P, 0.99)
    assert r.flagged == 0 and r.precision == 0.0 and r.recall == 0.0


def test_best_cutoff_minimizes_cost():
    # Missing a scam is 20x worse than a false alarm, so a low cutoff that catches all 3 wins.
    c = E.best_cutoff(Y, P, cost_missed=2000, cost_false_alarm=100)
    r = E.at_cutoff(Y, P, c)
    assert r.fn == 0
    curve = E.cost_curve(Y, P, 2000, 100)
    assert r.cost(2000, 100) == curve["cost"].min()


def test_cheap_misses_push_the_cutoff_up():
    low = E.best_cutoff(Y, P, cost_missed=2000, cost_false_alarm=100)
    high = E.best_cutoff(Y, P, cost_missed=100, cost_false_alarm=2000)
    assert high > low


def test_cost_curve_flags_fewer_as_cutoff_rises():
    curve = E.cost_curve(Y, P, 2000, 100)
    assert curve["flagged"].is_monotonic_decreasing


def test_cutoff_free_metrics():
    m = E.cutoff_free_metrics(Y, P)
    assert m["AUC"] == pytest.approx(18 / 21)  # 7 + 6 + 5 of 21 scam/real pairs ranked correctly
    assert 0 < m["PR AUC"] <= 1 and m["log loss"] > 0


def test_out_of_fold_leaves_the_fitted_model_alone():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = (X[:, 0] + rng.normal(scale=0.5, size=120) > 0.8).astype(int)
    model = LogisticRegression().fit(X, y)
    before = model.coef_.copy()
    oof = E.out_of_fold_probability(model, X, y, n_folds=3)
    assert oof.shape == (120,)
    assert np.array_equal(model.coef_, before)
    assert E.cutoff_free_metrics(y, oof)["AUC"] > 0.8


def test_roc_points_are_thinned():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 5000)
    p = rng.random(5000)
    pts = E.roc_points(y, p, max_points=200)
    assert len(pts) <= 200
    assert pts.iloc[0].tolist() == [0.0, 0.0] and pts.iloc[-1].tolist() == [1.0, 1.0]


def test_baselines():
    b = E.baselines(Y, 2000, 100)
    assert b == {"flag nothing": 3 * 2000, "flag everything": 7 * 100}
