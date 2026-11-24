"""Defining the prediction problem: target column, positive class, baseline.

No Streamlit here, so every function can be unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

DEFAULT_TARGET = "fraudulent"


def candidate_targets(df: pd.DataFrame) -> list[str]:
    """Columns that can be a yes/no target: exactly two distinct non-missing values.

    The default target comes first when present.
    """
    found = [c for c in df.columns if df[c].dropna().nunique() == 2]
    if DEFAULT_TARGET in found:
        found.remove(DEFAULT_TARGET)
        found.insert(0, DEFAULT_TARGET)
    return found


def class_values(y: pd.Series) -> list:
    """The two class values, sorted so the usual positive label (1, True, 'yes') is last."""
    return sorted(y.dropna().unique().tolist(), key=lambda v: str(v))


def default_positive(y: pd.Series):
    """Guess which value means 'scam': 1 / True / a 'yes'-like word, else the rarer class."""
    values = class_values(y)
    for v in values:
        if v is True or v == 1 or str(v).strip().lower() in {"1", "true", "yes", "fraud", "fraudulent", "scam", "fake"}:
            return v
    return y.value_counts().idxmin()


@dataclass
class ProblemSummary:
    n_rows: int
    n_missing_target: int
    n_positive: int
    n_negative: int
    positive_share: float
    baseline_accuracy: float   # always predicting the majority class
    baseline_recall: float     # share of positives the baseline catches
    majority_is_positive: bool


def summarize_problem(y: pd.Series, positive) -> ProblemSummary:
    """Class counts and the 'always predict the majority class' baseline."""
    labeled = y.dropna()
    n = len(labeled)
    n_pos = int((labeled == positive).sum())
    n_neg = n - n_pos
    majority_is_positive = n_pos > n_neg
    baseline_accuracy = (max(n_pos, n_neg) / n) if n else 0.0
    baseline_recall = 1.0 if majority_is_positive and n_pos else 0.0
    return ProblemSummary(
        n_rows=len(y),
        n_missing_target=int(y.isna().sum()),
        n_positive=n_pos,
        n_negative=n_neg,
        positive_share=(n_pos / n) if n else 0.0,
        baseline_accuracy=baseline_accuracy,
        baseline_recall=baseline_recall,
        majority_is_positive=majority_is_positive,
    )


def imbalance_level(positive_share: float) -> str:
    """Plain-language label for how rare the positive class is."""
    rare = min(positive_share, 1 - positive_share)
    if rare < 0.10:
        return "severe"
    if rare < 0.30:
        return "moderate"
    return "balanced"
