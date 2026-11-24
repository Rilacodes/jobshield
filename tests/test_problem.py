import pandas as pd
import pytest

from src import problem


def emscad_like(n_real=95, n_scam=5):
    return pd.DataFrame(
        {
            "job_id": range(n_real + n_scam),
            "telecommuting": [0, 1] * ((n_real + n_scam) // 2),
            "title": ["Clerk"] * (n_real + n_scam),
            "fraudulent": [0] * n_real + [1] * n_scam,
        }
    )


def test_candidates_put_fraudulent_first():
    assert problem.candidate_targets(emscad_like()) == ["fraudulent", "telecommuting"]


def test_candidates_skip_columns_without_two_values():
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "x", "x"], "c": ["y", "n", None]})
    assert problem.candidate_targets(df) == ["c"]


@pytest.mark.parametrize(
    "values, expected",
    [([0, 1, 0], 1), ([True, False], True), (["no", "yes", "no"], "yes"), (["real", "fake"], "fake")],
)
def test_default_positive_recognizes_common_labels(values, expected):
    assert problem.default_positive(pd.Series(values)) == expected


def test_default_positive_falls_back_to_rarer_class():
    assert problem.default_positive(pd.Series(["a", "a", "a", "b"])) == "b"


def test_baseline_on_emscad_proportions():
    df = emscad_like(n_real=17014, n_scam=866)
    s = problem.summarize_problem(df["fraudulent"], 1)
    assert (s.n_positive, s.n_negative) == (866, 17014)
    assert round(s.positive_share, 4) == 0.0484
    assert round(s.baseline_accuracy, 4) == 0.9516
    assert s.baseline_recall == 0.0
    assert problem.imbalance_level(s.positive_share) == "severe"


def test_missing_target_values_are_counted_and_excluded():
    y = pd.Series([0, 0, 1, None])
    s = problem.summarize_problem(y, 1)
    assert s.n_missing_target == 1
    assert s.n_positive + s.n_negative == 3


def test_imbalance_levels():
    assert problem.imbalance_level(0.5) == "balanced"
    assert problem.imbalance_level(0.2) == "moderate"
    assert problem.imbalance_level(0.95) == "severe"
