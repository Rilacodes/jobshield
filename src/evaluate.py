"""Evaluating models on the test set, and choosing a cutoff by cost.

The cutoff is chosen from OUT-OF-FOLD predictions on the training postings,
never from the test set, so the test results stay an honest preview of new
postings. No Streamlit here, so it can be unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import cross_val_predict

SEED = 42
CUTOFFS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def scam_probability(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def cutoff_free_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Metrics that judge the probabilities themselves (no cutoff needed)."""
    return {
        "AUC": float(roc_auc_score(y, p)),
        "PR AUC": float(average_precision_score(y, p)),
        "log loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
    }


@dataclass
class AtCutoff:
    cutoff: float
    tp: int   # scams flagged
    fn: int   # scams missed
    fp: int   # real postings flagged
    tn: int   # real postings passed

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / (self.tp + self.fn + self.fp + self.tn)

    @property
    def flagged(self) -> int:
        return self.tp + self.fp

    def cost(self, cost_missed: float, cost_false_alarm: float) -> float:
        return self.fn * cost_missed + self.fp * cost_false_alarm


def at_cutoff(y: np.ndarray, p: np.ndarray, cutoff: float) -> AtCutoff:
    """Flag a posting as a scam when its probability is at least the cutoff."""
    flag = p >= cutoff
    y = y.astype(bool)
    return AtCutoff(cutoff=float(cutoff), tp=int((flag & y).sum()), fn=int((~flag & y).sum()),
                    fp=int((flag & ~y).sum()), tn=int((~flag & ~y).sum()))


def cost_curve(y: np.ndarray, p: np.ndarray, cost_missed: float, cost_false_alarm: float,
               cutoffs: np.ndarray = CUTOFFS) -> pd.DataFrame:
    """Total cost, recall and precision at each cutoff."""
    rows = []
    for c in cutoffs:
        r = at_cutoff(y, p, c)
        rows.append({"cutoff": float(c), "cost": r.cost(cost_missed, cost_false_alarm),
                     "recall": r.recall, "precision": r.precision, "flagged": r.flagged})
    return pd.DataFrame(rows)


def best_cutoff(y: np.ndarray, p: np.ndarray, cost_missed: float, cost_false_alarm: float) -> float:
    """The cutoff with the lowest total cost (ties go to the higher cutoff: fewer false alarms)."""
    curve = cost_curve(y, p, cost_missed, cost_false_alarm)
    low = curve["cost"].min()
    return float(curve.loc[curve["cost"] == low, "cutoff"].max())


def out_of_fold_probability(model, X, y, n_folds: int = 3, groups=None) -> np.ndarray:
    """Each training posting's scam probability from a model that never saw it (or a copy of it).

    Uses the tuned model's settings (cloned, so the fitted model isn't changed).
    """
    from src.models import cv_splitter, usable_groups

    groups = usable_groups(y, groups, n_folds)
    cv = cv_splitter(n_folds, groups)
    return cross_val_predict(clone(model), X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]


def roc_points(y: np.ndarray, p: np.ndarray, max_points: int = 200) -> pd.DataFrame:
    """ROC curve thinned to at most `max_points` points for charting."""
    fpr, tpr, _ = roc_curve(y, p)
    if len(fpr) > max_points:
        keep = np.unique(np.linspace(0, len(fpr) - 1, max_points).astype(int))
        fpr, tpr = fpr[keep], tpr[keep]
    return pd.DataFrame({"false alarm rate": fpr, "scams caught (recall)": tpr})


def test_table(scores: dict[str, np.ndarray], y_test: np.ndarray, cv_auc: dict[str, float]) -> pd.DataFrame:
    """Cutoff-free test metrics for every model, with its CV AUC for comparison."""
    rows = []
    for name, p in scores.items():
        m = cutoff_free_metrics(y_test, p)
        rows.append({"model": name, "test AUC": m["AUC"], "CV AUC (step 5)": cv_auc.get(name, np.nan),
                     "test PR AUC": m["PR AUC"], "test log loss": m["log loss"]})
    return pd.DataFrame(rows).sort_values("test AUC", ascending=False).reset_index(drop=True)


def baselines(y: np.ndarray, cost_missed: float, cost_false_alarm: float) -> dict[str, float]:
    """Cost of the two lazy policies, for comparison."""
    n_scam = int(y.sum())
    n_real = int(len(y) - n_scam)
    return {"flag nothing": n_scam * cost_missed, "flag everything": n_real * cost_false_alarm}
