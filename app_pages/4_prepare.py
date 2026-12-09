"""Step 4: turn postings into model-ready features without leaking test data."""

import pandas as pd
import streamlit as st

from src import cats, ui
from src import features, state
from src.memory import release_memory

st.title("Step 4: Prepare")
ui.tagline("Models can't read, so we turn postings into numbers. No peeking at the test! 🙈", cat="ready")
df, target, positive = state.require_problem()

st.markdown(
    "Models can't read postings directly, so this step turns each posting into numbers. "
    "**The order matters:** JobShield first locks away a test set the models never see (no spoilers), then "
    "learns every transformation (word list, scaling, categories) from the training postings only. "
    "Otherwise information from the test set would leak in (like peeking at the exam answers), and step 6 would overstate how well "
    "the model works on new postings."
)

prev = state.get_prepared()
opts0 = prev.options if prev is not None else features.PrepOptions()

with st.form("prep"):
    st.subheader("Settings")
    test_pct = st.slider(
        "Test set size", 10, 40, int(opts0.test_size * 100), step=5, format="%d%%",
        help="Held back until step 6. The split keeps the same share of scams in both sets (stratified).",
    )
    group_dups = st.checkbox(
        "Keep copies of the same posting together (recommended)", opts0.group_duplicates,
        help="Some scam postings were posted many times. With this on, all postings with the same "
             "description go to the same side of the train/test split and of every CV fold, so the "
             "model is never tested on a posting it has effectively already seen.",
    )
    st.markdown("**Feature groups**")
    use_signals = st.checkbox(
        "Red flags and NLP signals", opts0.use_signals,
        help="Step 3's red flags and scam phrases, plus text length, pressure words "
             "(urgent, immediately, guaranteed...), exclamation marks and share of capital letters. Scaled.",
    )
    use_categories = st.checkbox(
        "Category dummies", opts0.use_categories,
        help="One yes/no column per value of industry, function, employment type, experience, education "
             "and country. Rare values are grouped together.",
    )
    use_tfidf = st.checkbox(
        "Words (TF-IDF)", opts0.use_tfidf,
        help="One column per common word, weighted by how distinctive it is (TF-IDF). "
             "The word list comes from training postings only.",
    )
    with st.expander("Advanced"):
        max_words = st.number_input("Words to keep (TF-IDF)", 500, 20000, opts0.tfidf_max_features, step=500)
        min_df = st.number_input("Ignore words in fewer than this many postings", 1, 100, opts0.tfidf_min_df)
        bigrams = st.checkbox("Also use two-word phrases (about 3× slower)", opts0.tfidf_bigrams)
        min_cat = st.number_input("Group category values with fewer postings than", 1, 500,
                                  opts0.min_category_count)
        id_cols = set(features.likely_id_columns(df))
        extra_drop = st.multiselect(
            "Also leave out these columns",
            [c for c in df.columns if c != target and c not in id_cols],
            default=[c for c in opts0.drop_columns if c in df.columns],
        )
    submitted = st.form_submit_button("Prepare data", type="primary")

if submitted:
    options = features.PrepOptions(
        test_size=test_pct / 100, use_signals=use_signals, use_categories=use_categories,
        use_tfidf=use_tfidf, tfidf_max_features=int(max_words), tfidf_min_df=int(min_df),
        tfidf_bigrams=bigrams, min_category_count=int(min_cat), drop_columns=list(extra_drop),
        group_duplicates=group_dups,
    )
    try:
        with cats.waiting("Splitting first, learning features second. Hold on...", "hold_on"):
            state.set_prepared(features.prepare(df, target, positive, options))
            release_memory()  # keeps the app under Streamlit Cloud's 1 GB limit
    except ValueError as err:
        st.error(str(err))
        st.stop()

prepared = state.get_prepared()
if prepared is None:
    cats.blocked("Pick your settings, then hit **Prepare data**. The cat is waiting.", "idle")
    st.stop()

# --- Results -----------------------------------------------------------------
st.divider()
st.subheader("Training and test sets (study guide vs. final exam)")
c1, c2, c3 = st.columns(3)
c1.metric("Training postings", f"{len(prepared.y_train):,}")
c2.metric("Test postings", f"{len(prepared.y_test):,}")
c3.metric("Features per posting", f"{prepared.n_features:,}")

split = pd.DataFrame({
    "set": ["Training", "Test"],
    "postings": [len(prepared.y_train), len(prepared.y_test)],
    "scams": [int(prepared.y_train.sum()), int(prepared.y_test.sum())],
})
split["share that are scams"] = split["scams"] / split["postings"]
st.dataframe(split, hide_index=True, width="stretch",
             column_config={"postings": st.column_config.NumberColumn(format="localized"),
                            "scams": st.column_config.NumberColumn(format="localized"),
                            "share that are scams": st.column_config.NumberColumn(format="percent")})
if prepared.grouping_note:
    st.warning(prepared.grouping_note, icon=":material/warning:")
elif prepared.options.group_duplicates:
    st.caption(
        f"The split is stratified (similar scam share in both sets) and grouped: "
        f"{prepared.n_in_duplicate_groups:,} postings share their description with at least one other "
        "posting, and each such group sits entirely in training or entirely in test. Because whole "
        "groups move together, the test set is about, not exactly, the size you chose."
    )
else:
    st.caption(
        "The scam share matches in both sets because the split is stratified. Copies of the same posting "
        f"may sit in both sets ({prepared.n_in_duplicate_groups:,} postings share a description with another), "
        "which can make test results look better than they will be on new postings."
    )

st.subheader("Features (what the models get to see)")
groups = pd.DataFrame({"feature group": list(prepared.group_sizes),
                       "columns": list(prepared.group_sizes.values())})
st.dataframe(groups, hide_index=True, width="stretch",
             column_config={"columns": st.column_config.NumberColumn(format="localized")})
left_out = ", ".join(f"`{c}`" for c in prepared.dropped)
st.caption(
    f"Left out: {left_out} (the target, row IDs and any columns you chose). "
    f"`location` is used through the `country` it starts with."
    + (f" {prepared.n_unlabeled_dropped:,} postings without a label were dropped."
       if prepared.n_unlabeled_dropped else "")
)

st.subheader("No-leakage checklist: watertight 💧")
st.markdown(
    "- :material/check: Test set split off **before** any feature was learned\n"
    + ("- :material/check: Copies of the same posting kept on one side of every split\n"
       if prepared.train_groups is not None else
       "- :material/close: Copies of the same posting may appear in both training and test\n")
    +
    "- :material/check: TF-IDF word list and weights learned from training postings only\n"
    "- :material/check: Scaling (means and spreads) learned from training postings only\n"
    "- :material/check: Which category values count as rare decided from training postings only\n"
    "- :material/check: Test postings stay untouched until step 6"
)

if prepared.options.use_signals:
    st.subheader("NLP signals: scam vs real (training postings)")
    nlp = ["pressure words per 100 words", "exclamation marks per 100 words",
           "share of capital letters", "text length (log words)"]
    means = features.signal_means_by_class(prepared, nlp)
    st.dataframe(means, hide_index=True, width="stretch",
                 column_config={"scam postings": st.column_config.NumberColumn(format="%.3f"),
                                "real postings": st.column_config.NumberColumn(format="%.3f")})
    st.caption(
        "Averages before scaling. Pressure words are urgency and too-good-to-be-true words "
        f"such as {', '.join(features.PRESSURE_WORDS[:6])}. Step 5 decides how much each signal helps."
    )

with st.expander("Preview the features of a few training postings"):
    # Work out the signal names once. Calling get_feature_names_out() inside the loop re-ran
    # every signal for each of ~5,000 features, which froze the page for minutes and made
    # Streamlit Cloud restart the app.
    signal_names = set(features.JobSignals().get_feature_names_out())
    signal_idx = [i for i, n in enumerate(prepared.feature_names) if n in signal_names]
    if signal_idx:
        preview = pd.DataFrame(prepared.X_train[:5][:, signal_idx].toarray(),
                               columns=[prepared.feature_names[i] for i in signal_idx])
        st.dataframe(preview.round(2), width="stretch")
        st.caption("Scaled values: 0 is average for the training set, +1 is one standard deviation above.")
    else:
        st.caption("Turn on Red flags and NLP signals to preview them.")

st.success("Features are ready and leak-free. Off to step 5, where the models hit the gym.", icon=":material/check:")
st.page_link("app_pages/5_model.py", label="Go to Step 5: Model & tune", icon=":material/arrow_forward:")
