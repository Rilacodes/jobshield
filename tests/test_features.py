import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from src import features as F


def synthetic(n=200, seed=0):
    rng = np.random.default_rng(seed)
    scam = rng.random(n) < 0.15
    scam[:4] = True  # make sure both classes exist
    real_titles = ["Software Engineer", "Teacher", "Nurse", "Accountant"]
    return pd.DataFrame({
        "job_id": range(1, n + 1),
        "title": np.where(scam, "Data Entry Clerk", rng.choice(real_titles, n)),
        "location": np.where(scam, "US, TX, Houston", "US, KS, Lawrence"),
        "company_profile": np.where(scam, None, "We are a real company with a long history."),
        "description": [
            (f"Work from home! Earn cash weekly, no experience needed. URGENT!! Ref {i // 2}" if s
             else f"Join our team to build products and support customers. Role {i}")
            for i, s in enumerate(scam)   # scams come in pairs of copies; real postings are unique
        ],
        "requirements": "Reliable and organized",
        "benefits": None,
        "salary_range": np.where(scam, "40000-80000", None),
        "telecommuting": scam.astype(int),
        "has_company_logo": (~scam).astype(int),
        "has_questions": rng.integers(0, 2, n),
        "employment_type": rng.choice(["Full-time", "Part-time", None], n),
        "required_experience": rng.choice(["Entry level", "Mid-Senior level"], n),
        "required_education": None,
        "function": rng.choice(["Administrative", "Engineering"], n),
        "industry": rng.choice(["Oil & Energy", "Education"], n),
        "fraudulent": scam.astype(int),
    })


@pytest.fixture(scope="module")
def prepared():
    return F.prepare(synthetic(), "fraudulent", 1, F.PrepOptions(tfidf_min_df=2, min_category_count=5))


def test_split_is_stratified_and_complete(prepared):
    n = len(prepared.y_train) + len(prepared.y_test)
    assert n == 200
    assert 20 <= len(prepared.y_test) <= 60          # grouped split: about 20%
    assert prepared.y_test.sum() > 0 and prepared.y_train.sum() > 0
    assert set(prepared.train_index).isdisjoint(prepared.test_index)


def test_target_and_ids_are_not_features(prepared):
    assert "fraudulent" not in prepared.input_columns
    assert "job_id" not in prepared.input_columns
    assert set(prepared.dropped) >= {"fraudulent", "job_id"}


def test_shapes_and_names_line_up(prepared):
    assert prepared.X_train.shape[1] == prepared.X_test.shape[1] == len(prepared.feature_names)
    assert set(prepared.group_sizes) == {"Red flags and NLP signals", "Category dummies", "Words (TF-IDF)"}
    assert "no company profile" in prepared.feature_names
    assert "phrase: data entry" in prepared.feature_names
    assert "industry = Oil & Energy" in prepared.feature_names
    assert any(n.startswith("word: ") for n in prepared.feature_names)


def test_word_list_comes_from_training_postings_only(prepared):
    data = F.add_derived(synthetic())
    train_text = F.combine_text(data.loc[prepared.train_index])
    expected = TfidfVectorizer(min_df=2, max_features=5000, stop_words="english",
                               token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b").fit(train_text)
    learned = prepared.preprocessor.named_transformers_["words"].named_steps["tfidf"]
    assert set(learned.vocabulary_) == set(expected.vocabulary_)


def test_scaling_uses_training_means(prepared):
    signal_cols = [i for i, n in enumerate(prepared.feature_names)
                   if n in F.JobSignals().get_feature_names_out()]
    train_means = np.asarray(prepared.X_train[:, signal_cols].mean(axis=0)).ravel()
    assert np.allclose(train_means, 0, atol=1e-6)  # centered on the training set, not the test set


def test_transform_new_handles_missing_fields(prepared):
    one = pd.DataFrame([{"title": "Data Entry Clerk", "description": "Earn cash from home!"}])
    x = prepared.transform_new(one)
    assert x.shape == (1, prepared.n_features)


def test_signals_on_a_known_posting():
    post = pd.DataFrame([{
        "title": "DATA ENTRY", "description": "Urgent! Work from home, earn now!",
        "company_profile": None, "requirements": "x", "benefits": None,
        "salary_range": "1-2", "telecommuting": 1, "has_company_logo": 0, "has_questions": 0,
        "employment_type": None,
    }])
    sig = pd.Series(F.JobSignals().transform(post)[0], index=F.JobSignals().get_feature_names_out())
    assert sig["no company profile"] == 1
    assert sig["salary listed"] == 1
    assert sig["remote work offered"] == 1
    assert sig["phrase: data entry"] == 1
    assert sig["phrase: work from home"] == 1
    assert sig["exclamation marks per 100 words"] > 0
    assert sig["pressure words per 100 words"] > 0  # "urgent", "now"


def test_readable_names():
    assert F.readable_name("signals__no company logo") == "no company logo"
    assert F.readable_name("words__entry") == "word: entry"
    assert F.readable_name("category__employment_type_Part-time") == "employment type = Part-time"
    assert F.readable_name("category__industry_infrequent_sklearn") == "industry = (rare values)"


def test_needs_both_classes():
    df = synthetic()
    df["fraudulent"] = 0
    with pytest.raises(ValueError, match="both scam and real"):
        F.prepare(df, "fraudulent", 1, F.PrepOptions())


def test_needs_a_feature_group():
    with pytest.raises(ValueError, match="at least one feature group"):
        F.prepare(synthetic(), "fraudulent", 1,
                  F.PrepOptions(use_signals=False, use_categories=False, use_tfidf=False))


def test_unlabeled_rows_are_dropped():
    df = synthetic()
    df.loc[10:14, "fraudulent"] = None
    p = F.prepare(df, "fraudulent", 1, F.PrepOptions(tfidf_min_df=2))
    assert p.n_unlabeled_dropped == 5
    assert len(p.y_train) + len(p.y_test) == 195


def test_signal_means_undo_scaling(prepared):
    means = F.signal_means_by_class(prepared, ["no company profile", "remote work offered"]).set_index("signal")
    # In the synthetic data every scam lacks a profile and offers remote work; no real posting does.
    assert means.loc["no company profile", "scam postings"] == pytest.approx(1.0)
    assert means.loc["no company profile", "real postings"] == pytest.approx(0.0, abs=1e-9)
    assert means.loc["remote work offered", "scam postings"] == pytest.approx(1.0)


def test_duplicate_groups_follow_the_description():
    df = pd.DataFrame({"description": ["Earn cash", "earn   CASH", "Teach kids", None, None],
                       "title": ["a", "b", "c", "x", "y"]})
    g = F.duplicate_groups(df)
    assert g[0] == g[1]            # same description, different spacing and case
    assert g[0] != g[2]
    assert g[3] != g[4]            # no description: grouped by all text, which differs here


def test_copies_never_straddle_the_split():
    df = synthetic(n=300)          # every synthetic scam shares one description
    p = F.prepare(df, "fraudulent", 1, F.PrepOptions(tfidf_min_df=2, min_category_count=5))
    groups = pd.Series(F.duplicate_groups(F.add_derived(df)), index=df.index)
    assert set(groups.loc[p.train_index]).isdisjoint(groups.loc[p.test_index])
    assert p.train_groups is not None and len(p.train_groups) == len(p.y_train)
    assert p.n_in_duplicate_groups > 0


def test_ungrouped_split_is_still_available():
    p = F.prepare(synthetic(), "fraudulent", 1,
                  F.PrepOptions(tfidf_min_df=2, group_duplicates=False))
    assert p.train_groups is None
    assert len(p.y_test) == 40


def test_falls_back_when_too_few_distinct_postings():
    df = synthetic()
    df["description"] = np.where(df["fraudulent"] == 1, "same scam text", "same real text")
    p = F.prepare(df, "fraudulent", 1, F.PrepOptions(tfidf_min_df=2))
    assert p.train_groups is None
    assert "Too few distinct postings" in p.grouping_note


def test_missing_country_becomes_not_given():
    df = synthetic()
    df.loc[:30, "location"] = None
    p = F.prepare(df, "fraudulent", 1, F.PrepOptions(tfidf_min_df=2, min_category_count=1))
    names = p.feature_names
    assert "country = (not given)" in names
    assert not any(n.endswith("= None") or n.endswith("= nan") for n in names)
