"""Explaining what the models rely on.

Three views, all honest about what they can and can't say:
- permutation importance: how much test AUC drops when one piece of
  information is scrambled (works for any model, but has no direction);
- LASSO weights: direction and size for the linear model;
- bootstrap: how often LASSO keeps each feature across resamples (stability).
Importance means "useful for prediction", never "causes scams".
No Streamlit here, so it can be unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score

from src.features import Prepared, readable_name
from src.models import lasso_logistic

SEED = 42


@dataclass
class Group:
    label: str
    start: int   # column range [start, end) in the feature matrix
    end: int
    kind: str    # "signal", "category" or "words"


def feature_groups(prepared: Prepared) -> list[Group]:
    """Pieces of information to scramble together.

    Each red flag / NLP signal is its own group; all dummies of one category
    column form one group; all TF-IDF words form one group. The pipeline puts
    each group's columns next to each other, so a group is a column range.
    """
    raw = [str(n) for n in prepared.preprocessor.get_feature_names_out()]
    groups: list[Group] = []
    i = 0
    while i < len(raw):
        prefix, _, rest = raw[i].partition("__")
        if prefix == "signals":
            groups.append(Group(rest, i, i + 1, "signal"))
            i += 1
            continue
        if prefix == "category":
            col = next(c for c in sorted(_category_columns(prepared), key=len, reverse=True)
                       if rest.startswith(c + "_"))
            j = i
            while j < len(raw) and raw[j].startswith(f"category__{col}_"):
                j += 1
            groups.append(Group(col.replace("_", " "), i, j, "category"))
            i = j
            continue
        if prefix == "words":
            j = i
            while j < len(raw) and raw[j].startswith("words__"):
                j += 1
            groups.append(Group("all words (TF-IDF)", i, j, "words"))
            i = j
            continue
        groups.append(Group(readable_name(raw[i]), i, i + 1, "other"))
        i += 1
    return groups


def _category_columns(prepared: Prepared) -> list[str]:
    if "category" not in prepared.preprocessor.named_transformers_:
        return []
    for name, _, cols in prepared.preprocessor.transformers_:
        if name == "category":
            return list(cols)
    return []


def _scramble(X: sparse.csr_matrix, group: Group, order: np.ndarray) -> sparse.csr_matrix:
    """X with the group's columns shuffled across rows (everything else unchanged)."""
    parts = []
    if group.start > 0:
        parts.append(X[:, : group.start])
    parts.append(X[order][:, group.start : group.end])
    if group.end < X.shape[1]:
        parts.append(X[:, group.end :])
    return sparse.hstack(parts, format="csr")


def permutation_importance(model, X, y, groups: list[Group], n_repeats: int = 3,
                           progress: Callable[[float], None] | None = None) -> pd.DataFrame:
    """Drop in AUC when each group is scrambled, averaged over `n_repeats` shuffles.

    Scrambling keeps the values but breaks their link to each posting, so a big
    drop means the model leans on that information.
    """
    X = sparse.csr_matrix(X)
    rng = np.random.default_rng(SEED)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    rows = []
    for k, g in enumerate(groups):
        drops = []
        for _ in range(n_repeats):
            order = rng.permutation(X.shape[0])
            p = model.predict_proba(_scramble(X, g, order))[:, 1]
            drops.append(base - roc_auc_score(y, p))
        rows.append({"information": g.label, "kind": g.kind, "AUC drop": float(np.mean(drops)),
                     "± (SD)": float(np.std(drops)), "columns": g.end - g.start})
        if progress:
            progress((k + 1) / len(groups))
    out = pd.DataFrame(rows).sort_values("AUC drop", ascending=False).reset_index(drop=True)
    out.attrs["base_auc"] = base
    return out


def column_sd(X) -> np.ndarray:
    """Standard deviation of every column of a (sparse) matrix."""
    X = sparse.csr_matrix(X)
    mean = np.asarray(X.mean(axis=0)).ravel()
    mean_sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
    return np.sqrt(np.clip(mean_sq - mean**2, 0, None))


def feature_kind(name: str) -> str:
    if name.startswith("word: "):
        return "word"
    if " = " in name:
        return "category"
    return "red flag / signal"


def lasso_weights(model, feature_names: list[str], X_train) -> pd.DataFrame:
    """Non-zero LASSO weights, ranked by standardized effect.

    Raw weights aren't comparable: a TF-IDF word is usually under 0.1 while the
    red-flag signals are scaled to a standard deviation of 1, so words get huge
    raw weights. 'effect' = weight x the feature's standard deviation on the
    training postings: the change in log-odds of 'scam' for a typical
    (one-SD) difference in that feature. Positive pushes toward scam.
    """
    coef = np.asarray(model.coef_).ravel()
    sd = column_sd(X_train)
    keep = np.flatnonzero(coef)
    df = pd.DataFrame({"feature": [feature_names[i] for i in keep], "weight": coef[keep],
                       "effect": coef[keep] * sd[keep]})
    df["kind"] = df["feature"].map(feature_kind)
    df["pushes toward"] = np.where(df["effect"] > 0, "scam", "real")
    return df.reindex(df["effect"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def bootstrap_lasso(X, y, C: float, feature_names: list[str], n_boot: int = 20, groups=None,
                    progress: Callable[[float], None] | None = None) -> pd.DataFrame:
    """Refit LASSO on `n_boot` bootstrap resamples of the training postings.

    Resamples with replacement. With `groups`, it resamples whole groups of
    copies (a cluster bootstrap), so a posting and its copies come in or out
    together. 'selected in' = share of resamples giving the feature a non-zero
    weight; the effect columns are standardized like lasso_weights().
    """
    X = sparse.csr_matrix(X)
    y = np.asarray(y)
    rng = np.random.default_rng(SEED)
    sd = column_sd(X)
    if groups is not None:
        groups = np.asarray(groups)
        uniq = np.unique(groups)
        members = {g: np.flatnonzero(groups == g) for g in uniq}

    def draw() -> np.ndarray:
        if groups is None:
            return rng.integers(0, X.shape[0], X.shape[0])
        picked = rng.choice(uniq, size=len(uniq), replace=True)
        return np.concatenate([members[g] for g in picked])

    effects = np.zeros((n_boot, X.shape[1]))
    for b in range(n_boot):
        idx = draw()
        while len(np.unique(y[idx])) < 2:    # each resample needs both classes
            idx = draw()
        effects[b] = lasso_logistic(C).fit(X[idx], y[idx]).coef_.ravel() * sd
        if progress:
            progress((b + 1) / n_boot)
    selected = (effects != 0).mean(axis=0)
    keep = np.flatnonzero(selected > 0)
    df = pd.DataFrame({
        "feature": [feature_names[i] for i in keep],
        "selected in": selected[keep],
        "mean effect": effects[:, keep].mean(axis=0),
        "5th pct": np.percentile(effects[:, keep], 5, axis=0),
        "95th pct": np.percentile(effects[:, keep], 95, axis=0),
    })
    df["kind"] = df["feature"].map(feature_kind)
    df["pushes toward"] = np.where(df["mean effect"] > 0, "scam", "real")
    df["_abs"] = df["mean effect"].abs()
    return (df.sort_values(["selected in", "_abs"], ascending=[False, False])
            .drop(columns="_abs").reset_index(drop=True))
