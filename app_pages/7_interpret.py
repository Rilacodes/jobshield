"""Step 7: explain what the models rely on, and how stable those red flags are."""

import streamlit as st

from src import cats, ui
from src import charts, interpret, models, state

st.title("Step 7: Interpret")
ui.tagline("Opening the black box. No magic, just math. 🔍", cat="company_future")
trained = state.require_trained()
prepared = state.get_prepared()
chosen = state.get_chosen()

st.markdown(
    "What makes JobShield tick? This step spills the tea with three views. "
    "**Importance means useful for prediction, not a cause**: a missing logo doesn't make a posting a "
    "scam; it's just common in the scams this dataset contains."
)

names = [n for n in models.SPECS if n in trained]
default = chosen["model"] if chosen and chosen["model"] in names else max(names, key=lambda n: trained[n].cv_auc)
model_name = st.selectbox("Model to explain", names, index=names.index(default),
                          help="Defaults to the model you chose in step 6.")
model = trained[model_name].model

# --- 1. Permutation importance ----------------------------------------------
st.header("1. What the model relies on (its secret sauce)")
st.markdown(
    "Scramble one piece of information across the test postings (keep its values, break their link to "
    "each posting) and see how much the AUC drops. A big drop means the model leans on it. "
    "This works for any model, but it shows how much, not in which direction."
)
key = f"perm::{model_name}::{id(model)}"
if key not in st.session_state:
    grind = st.empty()
    grind.markdown(cats.centered_html(["grinding"], 150), unsafe_allow_html=True)
    bar = st.progress(0.0, text="Scrambling each piece of information (scrambled, not stirred)...")
    groups = interpret.feature_groups(prepared)
    st.session_state[key] = interpret.permutation_importance(
        model, prepared.X_test, prepared.y_test, groups, n_repeats=3,
        progress=lambda f: bar.progress(f, text=f"Scrambling each piece of information... {f:.0%}"))
    bar.empty()
    grind.empty()
imp = st.session_state[key]
top = imp.head(15).copy()
words_row = imp[imp["kind"] == "words"]
lead = imp.iloc[0]
msg = (f"Scrambling **{lead['information']}** costs the most: AUC drops by **{lead['AUC drop']:.3f}** "
       f"(from {imp.attrs.get('base_auc', float('nan')):.3f}).")
non_words = imp[imp["kind"] != "words"]
if not words_row.empty and lead["kind"] == "words" and not non_words.empty:
    nxt = non_words.iloc[0]
    msg += (f" Among single red flags and categories, **{nxt['information']}** matters most "
            f"({nxt['AUC drop']:.3f}).")
st.markdown(msg)
st.altair_chart(
    charts.value_bars(top.assign(**{"AUC drop": top["AUC drop"].clip(lower=0)}), "information", "AUC drop",
                      "Drop in test AUC when scrambled", fmt=".3f"),
    width="stretch",
)
st.caption(
    "Single red flags show small drops partly because related information overlaps: scramble the logo "
    "flag and the company-profile flag and words still carry much of the same signal. Overlapping "
    "features share the credit."
)
with st.expander("Show as a table"):
    st.dataframe(imp, hide_index=True, width="stretch",
                 column_config={"AUC drop": st.column_config.NumberColumn(format="%.4f"),
                                "± (SD)": st.column_config.NumberColumn(format="%.4f")})

# --- 2. LASSO red flags ------------------------------------------------------
st.header("2. Red flags with a direction (LASSO lassos the important ones 🤠)")
lasso_name = "LASSO logistic regression"
if lasso_name not in trained:
    st.info("Train LASSO logistic regression in step 5 to see which red flags push toward scam or real.")
else:
    lasso = trained[lasso_name].model
    weights = interpret.lasso_weights(lasso, prepared.feature_names, prepared.X_train)
    st.markdown(
        f"LASSO keeps **{len(weights):,}** of {prepared.n_features:,} features (C = "
        f"{trained[lasso_name].best_params['C']:g}). Each kept feature has a direction. The **effect** is "
        "the change in the log-odds of *scam* for a typical (one standard deviation) difference in that "
        "feature, so words, categories and red flags compare fairly."
    )
    kinds = st.multiselect("Show", ["red flag / signal", "category", "word"],
                           default=["red flag / signal", "category", "word"])
    shown = weights[weights["kind"].isin(kinds)]
    left, right = st.columns(2)
    cfg = {"effect": st.column_config.NumberColumn(format="%+.2f"),
           "weight": None, "pushes toward": None}
    with left:
        st.markdown("**Pushes toward scam**")
        st.dataframe(shown[shown["effect"] > 0].head(12)[["feature", "kind", "effect"]],
                     hide_index=True, width="stretch", column_config=cfg)
    with right:
        st.markdown("**Pushes toward real**")
        st.dataframe(shown[shown["effect"] < 0].head(12)[["feature", "kind", "effect"]],
                     hide_index=True, width="stretch", column_config=cfg)
    st.caption(
        "Words like a company's name can rank high when that company posted many scams (repeat offenders): the model learns "
        "the template, not a general rule. Red flags such as a missing company profile generalize better."
    )

    # --- 3. Bootstrap stability ------------------------------------------------
    st.header("3. How stable are these red flags? Trust issues, tested")
    st.markdown(
        "Refit LASSO on many bootstrap resamples of the training postings (drawn with replacement, keeping "
        "copies of a posting together). A red flag that's **selected in** nearly every resample is a "
        "stable finding; one that comes and goes is a fair-weather friend."
    )
    c1, c2 = st.columns([1, 2])
    n_boot = c1.select_slider("Resamples", [10, 20, 50], value=20,
                              help="About 3-5 seconds per resample on EMSCAD.")
    run = c2.button("Run the bootstrap", type="primary")
    bkey = f"boot::{id(lasso)}::{n_boot}"
    if run:
        grind = st.empty()
        grind.markdown(cats.centered_html(["grinding"], 150), unsafe_allow_html=True)
        bar = st.progress(0.0, text="Refitting LASSO on resamples, again and again...")
        st.session_state[bkey] = interpret.bootstrap_lasso(
            prepared.X_train, prepared.y_train, float(trained[lasso_name].best_params["C"]),
            prepared.feature_names, n_boot=n_boot, groups=prepared.train_groups,
            progress=lambda f: bar.progress(f, text=f"Refitting LASSO on resamples... {f:.0%}"))
        bar.empty()
        grind.empty()
    boot = st.session_state.get(bkey)
    if boot is None:
        st.caption("Click **Run the bootstrap** to measure stability.")
    else:
        stable = boot[(boot["selected in"] >= 0.9) & (boot["kind"] != "word")]
        st.markdown(
            f"**{(boot['selected in'] >= 0.9).sum():,}** features were kept in at least 90% of "
            f"{n_boot} resamples, including **{len(stable)}** red flags and categories."
        )
        bshown = boot[boot["kind"].isin(kinds)].head(25)
        st.dataframe(
            bshown[["feature", "kind", "selected in", "mean effect", "5th pct", "95th pct", "pushes toward"]],
            hide_index=True, width="stretch",
            column_config={
                "selected in": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                "mean effect": st.column_config.NumberColumn(format="%+.2f"),
                "5th pct": st.column_config.NumberColumn("90% range from", format="%+.2f"),
                "95th pct": st.column_config.NumberColumn("to", format="%+.2f"),
            },
        )
        st.caption("A range that doesn't cross 0 means the direction held in at least 90% of resamples.")

st.page_link("app_pages/8_check_posting.py", label="Go to Step 8: Check a posting",
             icon=":material/arrow_forward:")
