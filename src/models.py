"""Training and tuning models with cross-validation on the training set only.

The test set from step 4 is never touched here; step 6 uses it once. No
Streamlit here, so it can be unit-tested.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier

SEED = 42


# Threads for random forest and XGBoost. Not -1 ("all CPUs"): a cloud server can report many
# more CPUs than the app may use, and every extra thread adds memory.
N_THREADS = 2


def _sklearn_at_least(major: int, minor: int) -> bool:
    parts = sklearn.__version__.split(".")
    return (int(parts[0]), int(parts[1])) >= (major, minor)


def lasso_logistic(C: float = 1.0) -> LogisticRegression:
    """L1-penalized (LASSO) logistic regression, written for old and new scikit-learn.

    scikit-learn 1.8 replaced penalty="l1" with l1_ratio=1.0.
    """
    common = dict(C=C, solver="liblinear", class_weight="balanced", max_iter=2000)
    if _sklearn_at_least(1, 8):
        return LogisticRegression(l1_ratio=1.0, **common)
    return LogisticRegression(penalty="l1", **common)


def _xgboost(scale_pos_weight: float):
    from xgboost import XGBClassifier  # imported here so the app still runs without xgboost
    return XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.5,
        scale_pos_weight=scale_pos_weight, tree_method="hist", eval_metric="auc",
        # Fewer histogram bins and a smaller node cache cut XGBoost's memory by about two thirds on
        # ~5,000 TF-IDF columns (CV AUC about 0.98 either way) and keep it under Streamlit Cloud's 1 GB.
        max_bin=32, max_cached_hist_node=256,
        n_jobs=N_THREADS, random_state=SEED,
    )


def xgboost_available() -> bool:
    """True if xgboost imports. On a Mac without OpenMP (libomp), the import
    raises XGBoostError rather than ImportError, so any failure counts as missing."""
    try:
        import xgboost  # noqa: F401
        return True
    except Exception:
        return False


@dataclass
class ModelSpec:
    name: str
    what_it_is: str
    make: Callable[[float], object]          # takes scale_pos_weight (real/scam ratio)
    grids: dict[str, dict[str, list]]        # "Quick" / "Thorough" -> parameter grid
    knobs: dict[str, str]                    # parameter -> plain-language meaning
    imbalance: str                           # how this model handles rare scams
    search_jobs: int                         # parallel folds. Keep 1: each extra worker process copies
                                             # the data and pushed the app past Streamlit Cloud's 1 GB.


SPECS: dict[str, ModelSpec] = {
    "LASSO logistic regression": ModelSpec(
        name="LASSO logistic regression",
        what_it_is="A weighted sum of features turned into a probability. The L1 penalty shrinks "
                   "unhelpful features' weights to exactly zero, so it also picks the red flags that matter.",
        make=lambda spw: lasso_logistic(),
        grids={"Quick": {"C": [0.1, 0.3, 1.0, 3.0, 10.0]},
               "Thorough": {"C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]}},
        knobs={"C": "How weak the penalty is: C = 1/λ. Larger C keeps more features (less shrinkage); "
                    "smaller C keeps fewer."},
        imbalance="Class weights: each scam counts about 20× as much as a real posting while training.",
        search_jobs=1,
    ),
    "Random forest": ModelSpec(
        name="Random forest",
        what_it_is="Hundreds of decision trees, each grown on a bootstrap sample and a random subset of "
                   "features at every split; their votes are averaged.",
        make=lambda spw: RandomForestClassifier(
            n_estimators=200, class_weight="balanced_subsample", n_jobs=N_THREADS, random_state=SEED),
        grids={"Quick": {"max_features": ["sqrt", 0.05]},
               "Thorough": {"max_features": ["sqrt", "log2", 0.05], "min_samples_leaf": [1, 3]}},
        knobs={"max_features": "Features each split may choose from (m). Smaller m makes trees more "
                               "different from each other; 'sqrt' means √p.",
               "min_samples_leaf": "Smallest group of postings a leaf may hold; larger means simpler trees."},
        imbalance="Balanced class weights inside every bootstrap sample.",
        search_jobs=1,
    ),
    "Gradient boosting (XGBoost)": ModelSpec(
        name="Gradient boosting (XGBoost)",
        what_it_is="Small trees built one after another, each correcting the errors of the trees before it.",
        make=_xgboost,
        grids={"Quick": {"max_depth": [3, 6]},
               "Thorough": {"max_depth": [3, 6], "learning_rate": [0.05, 0.1], "n_estimators": [200, 400]}},
        knobs={"max_depth": "How many questions deep each small tree can go.",
               "learning_rate": "How much each new tree is allowed to correct; smaller is slower but steadier.",
               "n_estimators": "How many trees are added in sequence."},
        imbalance="scale_pos_weight: scams are weighted by the real-to-scam ratio (about 20).",
        search_jobs=1,
    ),
    "Neural network": ModelSpec(
        name="Neural network",
        what_it_is="Layers of ReLU units that combine features in flexible, nonlinear ways. Stops early "
                   "when a validation slice of the training data stops improving.",
        make=lambda spw: MLPClassifier(alpha=1e-3, early_stopping=True, max_iter=50, random_state=SEED),
        grids={"Quick": {"hidden_layer_sizes": [(32,), (64,)]},
               "Thorough": {"hidden_layer_sizes": [(32,), (64,), (64, 32)], "alpha": [1e-4, 1e-3]}},
        knobs={"hidden_layer_sizes": "Units in each hidden layer, e.g. (64,) = one layer of 64 units.",
               "alpha": "L2 penalty on the weights, like ridge regression; larger means more shrinkage."},
        imbalance="No class weights (scikit-learn's network doesn't support them). AUC doesn't depend on "
                  "a cutoff, and step 6 picks the cutoff by cost.",
        search_jobs=1,
    ),
}


def available_models() -> list[str]:
    return [n for n in SPECS if n != "Gradient boosting (XGBoost)" or xgboost_available()]


@dataclass
class Trained:
    name: str
    model: object                 # refit on ALL training postings with the best settings
    best_params: dict
    cv_auc: float
    cv_auc_sd: float
    cv_results: pd.DataFrame      # one row per setting tried
    seconds: float
    n_folds: int


def _format_params(params: dict) -> str:
    return ", ".join(f"{k} = {v}" for k, v in params.items())


def usable_groups(y, groups, n_folds: int):
    """The groups if a grouped, stratified k-fold is possible; otherwise None (ordinary k-fold)."""
    if groups is None:
        return None
    y, groups = np.asarray(y), np.asarray(groups)
    ok = all(len(np.unique(groups[y == c])) >= n_folds for c in np.unique(y))
    return groups if ok else None


def cv_splitter(n_folds: int, groups=None):
    """Stratified k-fold; grouped (copies of a posting stay in one fold) when groups are given."""
    if groups is not None:
        return StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    return StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)


def tune(name: str, X, y, mode: str = "Quick", n_folds: int = 3, groups=None) -> Trained:
    """Grid search with stratified k-fold CV (AUC) on the training set, then refit on all of it.

    Pass `groups` (duplicate-group ids from step 4) so copies of a posting never
    sit on both sides of a fold.
    """
    spec = SPECS[name]
    spw = float((y == 0).sum() / max((y == 1).sum(), 1))
    grid = spec.grids[mode]
    groups = usable_groups(y, groups, n_folds)
    cv = cv_splitter(n_folds, groups)
    search = GridSearchCV(spec.make(spw), grid, scoring="roc_auc", cv=cv, refit=True,
                          n_jobs=spec.search_jobs, error_score="raise")
    start = time.perf_counter()
    search.fit(X, y, groups=groups)
    seconds = time.perf_counter() - start
    res = pd.DataFrame(search.cv_results_)
    rows = pd.DataFrame({
        "setting": [_format_params(p) for p in res["params"]],
        "CV AUC": res["mean_test_score"],
        "± (SD across folds)": res["std_test_score"],
        "seconds per fit": res["mean_fit_time"],
    })
    for p in grid:
        rows[p] = [str(v) for v in res[f"param_{p}"]]
    rows["best"] = res["rank_test_score"] == 1
    best = int(search.best_index_)
    return Trained(
        name=name, model=search.best_estimator_, best_params=search.best_params_,
        cv_auc=float(res["mean_test_score"][best]), cv_auc_sd=float(res["std_test_score"][best]),
        cv_results=rows.sort_values("CV AUC", ascending=False).reset_index(drop=True),
        seconds=seconds, n_folds=n_folds,
    )


def lasso_path(X, y, Cs: list[float]) -> pd.DataFrame:
    """How many features LASSO keeps (non-zero weight) at each C, fit on all training postings."""
    rows = []
    for C in Cs:
        m = lasso_logistic(C).fit(X, y)
        rows.append({"C": C, "features kept": int(np.count_nonzero(m.coef_))})
    return pd.DataFrame(rows)


def comparison_table(trained: dict[str, Trained]) -> pd.DataFrame:
    rows = [{"model": t.name, "CV AUC": t.cv_auc, "± (SD across folds)": t.cv_auc_sd,
             "best setting": _format_params(t.best_params), "tuning time (s)": t.seconds}
            for t in trained.values()]
    return pd.DataFrame(rows).sort_values("CV AUC", ascending=False).reset_index(drop=True)
