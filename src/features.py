"""Turning raw postings into model-ready features, without leaking test data.

Everything the models learn from is built by ONE scikit-learn pipeline
(`build_preprocessor`). Step 4 fits it on the training rows only, then uses it
to transform the test rows, and step 8 uses the same fitted pipeline to score a
posting pasted by a user. No Streamlit here, so it can be unit-tested.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.explore import SCAM_PHRASES, add_derived
from src.data import likely_id_columns

TEXT_COLUMNS = ["title", "company_profile", "description", "requirements", "benefits"]
CATEGORY_COLUMNS = ["employment_type", "required_experience", "required_education",
                    "function", "industry", "country"]
BINARY_COLUMNS = ["telecommuting", "has_company_logo", "has_questions"]
# Columns describing where/what that we don't feed directly (free text or replaced by 'country').
NOT_USED_DIRECTLY = ["location", "department", "salary_range"]

# Pressure-tactic words: urgency and too-good-to-be-true promises.
PRESSURE_WORDS = [
    "urgent", "urgently", "immediately", "asap", "hurry", "limited", "today", "now",
    "quick", "quickly", "fast", "instant", "guaranteed", "easy", "unlimited", "bonus",
]
_PRESSURE = re.compile(r"\b(?:" + "|".join(PRESSURE_WORDS) + r")\b")
_WORD = re.compile(r"\b\w+\b")
_UPPER = re.compile(r"[A-Z]")
_LETTER = re.compile(r"[A-Za-z]")


def _text(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Text columns joined with spaces, one column at a time (much faster than row by row)."""
    present = [c for c in cols if c in df.columns]
    out = pd.Series("", index=df.index, dtype=object)
    for c in present:
        out = out + " " + df[c].fillna("").astype(str)
    return out.str.strip()


def duplicate_groups(df: pd.DataFrame) -> np.ndarray:
    """A group id per posting: postings with the same description share an id.

    Copies of a posting (scam templates were often posted many times) must stay
    on the same side of every split, or the test set and CV folds would contain
    postings the model has effectively already seen. Postings without a
    description are grouped by all their text instead.
    """
    desc = df["description"] if "description" in df.columns else pd.Series("", index=df.index)
    key = desc.fillna("").astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    full = _text(df, TEXT_COLUMNS).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    key = key.where(key != "", "all:" + full)
    return pd.factorize(key)[0]


def can_group(y: np.ndarray, groups: np.ndarray, n_splits: int) -> bool:
    """A grouped, stratified split needs at least `n_splits` distinct postings in each class."""
    return all(len(np.unique(groups[y == c])) >= n_splits for c in np.unique(y))


def missing_to_nan(df: pd.DataFrame) -> pd.DataFrame:
    """Treat every kind of missing value (None, pd.NA, NaN) as NaN, so the imputer catches it."""
    df = pd.DataFrame(df).astype(object)
    return df.where(df.notna(), np.nan)


def combine_text(df: pd.DataFrame) -> np.ndarray:
    """All text fields joined into one string per posting (input to TF-IDF)."""
    return _text(df, TEXT_COLUMNS).to_numpy()


class JobSignals(BaseEstimator, TransformerMixin):
    """Hand-built signals from Step 3's findings, plus NLP features.

    Each output column has a plain-language name (see get_feature_names_out),
    so steps 5-7 can explain what a model relies on. It learns nothing from the
    data, so it can't leak test information.
    """

    def fit(self, X, y=None):
        return self

    def _signals(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        # Posting details (Step 3 red flags)
        for col, name in [("has_company_logo", "has company logo"),
                          ("has_questions", "has screening questions"),
                          ("telecommuting", "remote work offered")]:
            out[name] = pd.to_numeric(X[col], errors="coerce").fillna(0) if col in X else 0.0
        for col, name in [("company_profile", "no company profile"),
                          ("requirements", "no requirements listed"),
                          ("benefits", "no benefits listed"),
                          ("employment_type", "no employment type")]:
            if col in X:
                out[name] = (X[col].isna() | (X[col].astype(str).str.strip() == "")).astype(float)
            else:
                out[name] = 1.0
        out["salary listed"] = X["salary_range"].notna().astype(float) if "salary_range" in X else 0.0

        # Scam phrases (Step 3), searched in the posting's own text
        own = _text(X, ["title", "description", "requirements", "benefits"]).str.lower()
        for label, pattern in SCAM_PHRASES.items():
            out[f"phrase: {label}"] = own.str.contains(pattern, regex=True).astype(float)

        # NLP: length, pressure tactics, shouting
        allt = _text(X, TEXT_COLUMNS)
        n_words = allt.str.count(_WORD.pattern)
        out["text length (log words)"] = np.log1p(n_words)
        pressure = allt.str.lower().str.count(_PRESSURE.pattern)
        out["pressure words per 100 words"] = 100 * pressure / n_words.clip(lower=1)
        out["exclamation marks per 100 words"] = 100 * allt.str.count("!") / n_words.clip(lower=1)
        upper = np.array([len(_UPPER.findall(t)) for t in allt], dtype=float)
        letters = np.array([len(_LETTER.findall(t)) for t in allt], dtype=float)
        out["share of capital letters"] = upper / np.clip(letters, 1, None)
        return out.astype(float)

    def transform(self, X):
        return self._signals(pd.DataFrame(X)).to_numpy()

    def get_feature_names_out(self, input_features=None):
        sample = pd.DataFrame({c: [None] for c in TEXT_COLUMNS})
        return np.array(self._signals(sample).columns, dtype=object)


@dataclass
class PrepOptions:
    test_size: float = 0.2
    seed: int = 42
    use_signals: bool = True
    use_categories: bool = True
    use_tfidf: bool = True
    tfidf_max_features: int = 5000
    tfidf_min_df: int = 5
    tfidf_bigrams: bool = False   # two-word phrases: ~3x slower; scam phrases are already signals
    min_category_count: int = 20
    drop_columns: list[str] = field(default_factory=list)
    group_duplicates: bool = True  # keep copies of a posting on one side of every split


def build_preprocessor(columns: list[str], options: PrepOptions) -> ColumnTransformer:
    """One pipeline for all features. Fit it on training rows only."""
    parts = []
    signal_cols = [c for c in TEXT_COLUMNS + BINARY_COLUMNS + ["salary_range", "employment_type"]
                   if c in columns]
    if options.use_signals and signal_cols:
        parts.append(("signals", Pipeline([("make", JobSignals()), ("scale", StandardScaler())]),
                      signal_cols))
    cat_cols = [c for c in CATEGORY_COLUMNS if c in columns]
    if options.use_categories and cat_cols:
        parts.append(("category", Pipeline([
            ("missing", FunctionTransformer(missing_to_nan, feature_names_out="one-to-one")),
            ("fill", SimpleImputer(strategy="constant", fill_value="(not given)", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=options.min_category_count)),
        ]), cat_cols))
    text_cols = [c for c in TEXT_COLUMNS if c in columns]
    if options.use_tfidf and text_cols:
        parts.append(("words", Pipeline([
            ("join", FunctionTransformer(combine_text, feature_names_out="one-to-one")),
            ("tfidf", TfidfVectorizer(max_features=options.tfidf_max_features,
                                      min_df=options.tfidf_min_df, ngram_range=(1, 2) if options.tfidf_bigrams else (1, 1),
                                      stop_words="english", sublinear_tf=True,
                                      token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")),
        ]), text_cols))
    if not parts:
        raise ValueError("Choose at least one feature group, and make sure the data has matching columns.")
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=1.0,
                             verbose_feature_names_out=True)


@dataclass
class Prepared:
    """Everything steps 5-8 need. Built only by prepare()."""
    target: str
    positive: object
    options: PrepOptions
    dropped: list[str]
    preprocessor: ColumnTransformer
    X_train: sparse.csr_matrix
    X_test: sparse.csr_matrix
    y_train: np.ndarray            # 1 = scam, 0 = real
    y_test: np.ndarray
    feature_names: list[str]
    group_sizes: dict[str, int]
    train_index: pd.Index
    test_index: pd.Index
    n_unlabeled_dropped: int
    input_columns: list[str]     # raw columns the pipeline expects
    train_groups: np.ndarray | None = None   # duplicate-group id per training row (for CV), or None
    n_in_duplicate_groups: int = 0           # postings that share their text with another posting
    grouping_note: str = ""                  # set when copies couldn't be kept together

    def transform_new(self, postings: pd.DataFrame) -> sparse.csr_matrix:
        """Features for new postings (for example, one pasted in step 8).

        Fields the posting doesn't have are treated as blank, exactly like a
        missing value in the training data.
        """
        data = add_derived(postings)
        for col in self.input_columns:
            if col not in data.columns:
                data[col] = np.nan
        return sparse.csr_matrix(self.preprocessor.transform(data[self.input_columns]))

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]


def readable_name(name: str) -> str:
    """'signals__no company logo' -> 'no company logo'; 'words__data entry' -> 'word: data entry'."""
    group, _, rest = name.partition("__")
    if group == "words":
        return f"word: {rest}"
    if group == "category":
        for col in sorted(CATEGORY_COLUMNS, key=len, reverse=True):
            if rest.startswith(col + "_"):
                level = rest[len(col) + 1:]
                if level == "infrequent_sklearn":
                    level = "(rare values)"
                return f"{col.replace('_', ' ')} = {level}"
        return rest
    return rest


def prepare(df: pd.DataFrame, target: str, positive, options: PrepOptions) -> Prepared:
    """Split first, then fit every transformation on the training rows only."""
    data = add_derived(df)
    n_before = len(data)
    data = data[data[target].notna()]
    y = (data[target] == positive).astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        raise ValueError("The target needs both scam and real postings to train a model.")

    dropped = sorted(set(likely_id_columns(data)) | set(options.drop_columns) | {target})
    X = data.drop(columns=[c for c in dropped if c in data.columns])

    min_class = int(min(y.sum(), len(y) - y.sum()))
    if min_class < 2:
        raise ValueError("Each class needs at least 2 postings to split into training and test sets.")
    groups = duplicate_groups(data)
    sizes = np.bincount(groups)
    n_dup = int((sizes[groups] > 1).sum())
    n_splits = max(2, int(round(1 / options.test_size)))
    grouping_note = ""
    use_groups = options.group_duplicates and can_group(y, groups, n_splits)
    if options.group_duplicates and not use_groups:
        grouping_note = ("Too few distinct postings to keep copies together, so an ordinary stratified "
                         "split was used. Copies of a posting may appear in both training and test.")
    if use_groups:
        # Stratified *group* split: about test_size of postings (and of scams) go to the test set,
        # and every copy of a posting lands on the same side.
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=options.seed)
        train_pos, test_pos = next(splitter.split(X, y, groups))
        X_train, X_test = X.iloc[train_pos], X.iloc[test_pos]
        y_train, y_test = y[train_pos], y[test_pos]
        train_groups = groups[train_pos]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=options.test_size, random_state=options.seed, stratify=y,
        )
        train_groups = None

    pre = build_preprocessor(list(X.columns), options)
    Xtr = sparse.csr_matrix(pre.fit_transform(X_train))   # learns vocabulary, scaling, categories
    Xte = sparse.csr_matrix(pre.transform(X_test))        # only applies them
    names = [str(n) for n in pre.get_feature_names_out()]
    groups = {"signals": "Red flags and NLP signals", "category": "Category dummies", "words": "Words (TF-IDF)"}
    sizes = {}
    for n in names:
        label = groups.get(n.partition("__")[0], "Other")
        sizes[label] = sizes.get(label, 0) + 1
    return Prepared(
        target=target, positive=positive, options=options, dropped=dropped, preprocessor=pre,
        X_train=Xtr, X_test=Xte, y_train=y_train, y_test=y_test,
        feature_names=[readable_name(n) for n in names], group_sizes=sizes,
        train_index=X_train.index, test_index=X_test.index,
        n_unlabeled_dropped=n_before - len(data),
        input_columns=list(X.columns),
        train_groups=train_groups,
        n_in_duplicate_groups=n_dup,
        grouping_note=grouping_note,
    )


def signal_means_by_class(prepared: Prepared, names: list[str]) -> pd.DataFrame:
    """Average of each signal for scam vs real TRAINING postings, in original units.

    Reads the already-built training features and undoes the scaling, so it
    needs no recomputation and never touches the test set.
    """
    if "signals" not in prepared.preprocessor.named_transformers_:
        return pd.DataFrame(columns=["signal", "scam postings", "real postings"])
    pipe = prepared.preprocessor.named_transformers_["signals"]
    signal_names = list(pipe.named_steps["make"].get_feature_names_out())
    cols = [prepared.feature_names.index(n) for n in signal_names]
    raw = pipe.named_steps["scale"].inverse_transform(prepared.X_train[:, cols].toarray())
    raw = pd.DataFrame(raw, columns=signal_names)
    scam = prepared.y_train == 1
    keep = [n for n in names if n in signal_names]
    return pd.DataFrame({"signal": keep,
                         "scam postings": [raw.loc[scam, n].mean() for n in keep],
                         "real postings": [raw.loc[~scam, n].mean() for n in keep]})
