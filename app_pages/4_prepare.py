"""Step 4: turn postings into model-ready features without leaking test data."""

import pandas as pd
import streamlit as st

from src import features, state

st.title("Step 4: Prepare")
df, target, positive = state.require_problem()

st.markdown(
    "Models can't read postings directly, so this step turns each posting into numbers. "
    "**The order matters:** JobShield first sets aside a test set the models never see, then "
    "learns every transformation (word list, scaling, categories) from the training postings only. "
    "Otherwise information from the test set would leak in, and step 6 would overstate how well "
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
    )
    try:
        with st.spinner("Splitting, then learning features from the training postings..."):
            state.set_prepared(features.prepare(df, target, positive, options))
    except ValueError as err:
        st.error(str(err))
        st.stop()

prepared = state.get_prepared()
if prepared is None:
    st.info("Choose the settings above, then click **Prepare data**.")
    st.stop()

# --- Results -----------------------------------------------------------------
st.divider()
st.subheader("Training and test sets")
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
st.dataframe(split, hide_index=True, use_container_width=True,
             column_config={"postings": st.column_config.NumberColumn(format="localized"),
                            "scams": st.column_config.NumberColumn(format="localized"),
                            "share that are scams": st.column_config.NumberColumn(format="percent")})
st.caption("The scam share matches in both sets because the split is stratified.")

st.subheader("Features")
groups = pd.DataFrame({"feature group": list(prepared.group_sizes),
                       "columns": list(prepared.group_sizes.values())})
st.dataframe(groups, hide_index=True, use_container_width=True,
             column_config={"columns": st.column_config.NumberColumn(format="localized")})
left_out = ", ".join(f"`{c}`" for c in prepared.dropped)
st.caption(
    f"Left out: {left_out} (the target, row IDs and any columns you chose). "
    f"`location` is used through the `country` it starts with."
    + (f" {prepared.n_unlabeled_dropped:,} postings without a label were dropped."
       if prepared.n_unlabeled_dropped else "")
)

st.subheader("No-leakage checklist")
st.markdown(
    "- :material/check: Test set split off **before** any feature was learned\n"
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
    st.dataframe(means, hide_index=True, use_container_width=True,
                 column_config={"scam postings": st.column_config.NumberColumn(format="%.3f"),
                                "real postings": st.column_config.NumberColumn(format="%.3f")})
    st.caption(
        "Averages before scaling. Pressure words are urgency and too-good-to-be-true words "
        f"such as {', '.join(features.PRESSURE_WORDS[:6])}. Step 5 decides how much each signal helps."
    )

with st.expander("Preview the features of a few training postings"):
    signal_idx = [i for i, n in enumerate(prepared.feature_names) if n in
                  features.JobSignals().get_feature_names_out()]
    if signal_idx:
        preview = pd.DataFrame(prepared.X_train[:5][:, signal_idx].toarray(),
                               columns=[prepared.feature_names[i] for i in signal_idx])
        st.dataframe(preview.round(2), use_container_width=True)
        st.caption("Scaled values: 0 is average for the training set, +1 is one standard deviation above.")
    else:
        st.caption("Turn on Red flags and NLP signals to preview them.")

st.success("Features are ready. Continue to step 5 to train models.", icon=":material/check:")
st.page_link("app_pages/5_model.py", label="Go to Step 5: Model & tune", icon=":material/arrow_forward:")
