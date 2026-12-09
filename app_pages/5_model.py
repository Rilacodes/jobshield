"""Step 5: train several models and tune each one by cross-validation on the training set."""

import pandas as pd
import streamlit as st

from src import cats, ui
from src import charts, models, state
from src.memory import release_memory

st.title("Step 5: Model & tune")
ui.tagline("Training day. Four models walk into a cross-validation... 🏋️", cat="coffee_stack")
prepared = state.require_prepared()

st.markdown(
    "Four models enter, one leaves with the best score. JobShield tunes each one's settings by **cross-validation**: "
    "the training postings are cut into k folds; each setting is trained on k−1 folds and scored on "
    "the fold it didn't see, and the scores are averaged. Only the **training** postings are used, and "
    "copies of the same posting always stay in the same fold. The test set stays locked in the vault until step 6."
)
st.caption(
    "Score = **AUC**: the chance that the model ranks a random scam above a random real posting. "
    "0.5 is a coin flip; 1.0 is a psychic. It needs no cutoff, so it's fair even though scams are rare."
)

available = models.available_models()
if len(available) < len(models.SPECS):
    st.caption(
        "XGBoost couldn't be loaded, so gradient boosting is hidden; the other models work. "
        "Fix: `pip install -r requirements.txt`, and on a Mac also `brew install libomp`."
    )

with st.form("train"):
    chosen = st.multiselect("Models to train", available, default=available)
    c1, c2 = st.columns(2)
    mode = c1.radio("Tuning", ["Quick", "Thorough"], horizontal=True,
                    help="Quick tries 2-5 settings per model: about 3-6 minutes for all four models on EMSCAD, "
                         "mostly gradient boosting. Thorough tries more combinations and can take much longer.")
    folds = c2.radio("Cross-validation folds (k)", [3, 5], horizontal=True,
                     help="More folds give a steadier estimate but take longer.")
    go = st.form_submit_button("Train and tune", type="primary")

if go:
    if not chosen:
        st.error("Pick at least one model.")
        st.stop()
    results = dict(state.get_trained())
    with st.status("Training models... they're lifting 🏋️", expanded=True) as status:
        pic1, pic2, _ = st.columns([1, 1, 3])
        with pic1:
            cats.show("training", 150)
        with pic2:
            cats.show("coffee_stack", 150)
        for name in chosen:
            n_settings = 1
            for values in models.SPECS[name].grids[mode].values():
                n_settings *= len(values)
            st.write(f"**{name}**: {n_settings} setting(s) × {folds} folds...")
            results[name] = models.tune(name, prepared.X_train, prepared.y_train, mode=mode, n_folds=folds,
                                        groups=prepared.train_groups)
            release_memory()  # keeps the app under Streamlit Cloud's 1 GB limit
            st.write(f"Done in {results[name].seconds:.0f} s. CV AUC {results[name].cv_auc:.3f}.")
        if "LASSO logistic regression" in chosen:
            st.write("Counting the features LASSO keeps at each C...")
            Cs = models.SPECS["LASSO logistic regression"].grids[mode]["C"]
            st.session_state["lasso_path"] = models.lasso_path(prepared.X_train, prepared.y_train, Cs)
        status.update(label="All models trained", state="complete", expanded=False)
    state.set_trained(results)

trained = state.get_trained()
if not trained:
    cats.blocked("Pick your fighters above, then click **Train and tune**.", "idle")
    st.stop()

# --- Comparison ---------------------------------------------------------------
st.divider()
st.header("How the models compare: the leaderboard 🏆")
table = models.comparison_table(trained)
best = table.iloc[0]
st.markdown(
    f"**{best['model']}** has the highest cross-validated AUC: **{best['CV AUC']:.3f}** "
    f"(± {best['± (SD across folds)']:.3f} across folds). Every model is far above 0.5, the score of a coin flip."
)
if len(table) > 1:
    gap = table.iloc[0]["CV AUC"] - table.iloc[1]["CV AUC"]
    if gap < table.iloc[0]["± (SD across folds)"] + table.iloc[1]["± (SD across folds)"]:
        st.caption(
            f"The gap to {table.iloc[1]['model']} ({gap:.3f}) is about as big as the fold-to-fold "
            "variation, so call it a photo finish. Step 6 settles it on the untouched test set."
        )
    st.altair_chart(charts.score_dots(table, "model", "CV AUC", "± (SD across folds)"),
                    width="stretch")
with st.expander("Show as a table"):
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"CV AUC": st.column_config.NumberColumn(format="%.4f"),
                                "± (SD across folds)": st.column_config.NumberColumn(format="%.4f"),
                                "tuning time (s)": st.column_config.NumberColumn(format="%.0f")})

# --- Each model ------------------------------------------------------------
st.header("How each model was tuned (behind the scenes)")
for name in [n for n in models.SPECS if n in trained]:
    t = trained[name]
    spec = models.SPECS[name]
    with st.expander(f"{name}: CV AUC {t.cv_auc:.3f}, best {models._format_params(t.best_params)}"):
        st.markdown(f"**What it is.** {spec.what_it_is}")
        st.markdown(f"**Rare scams.** {spec.imbalance}")
        st.markdown("**Settings tuned:**\n" + "\n".join(
            f"- `{k}`: {v}" for k, v in spec.knobs.items() if k in t.cv_results.columns))
        if name == "LASSO logistic regression" and t.cv_results["C"].nunique() > 1:
            curve = t.cv_results.assign(C=t.cv_results["C"].astype(float)).sort_values("C")
            st.altair_chart(charts.tuning_curve(curve, "C", "CV AUC", "± (SD across folds)",
                                                log_x=True, param_title="C (log scale): larger = weaker penalty"),
                            width="stretch")
            path = st.session_state.get("lasso_path")
            if path is not None and len(path):
                kept = path.set_index("C")["features kept"]
                best_c = float(t.best_params["C"])
                st.markdown(
                    f"LASSO keeps **{kept.get(best_c, kept.iloc[-1]):,}** of {prepared.n_features:,} features "
                    f"at the best C = {best_c:g}. A stronger penalty (smaller C) keeps fewer: "
                    + ", ".join(f"{int(v):,} at C = {c:g}" for c, v in kept.items()) + "."
                )
        st.dataframe(
            t.cv_results.drop(columns=[c for c in spec.knobs if c in t.cv_results.columns]),
            hide_index=True, width="stretch",
            column_config={"CV AUC": st.column_config.NumberColumn(format="%.4f"),
                           "± (SD across folds)": st.column_config.NumberColumn(format="%.4f"),
                           "seconds per fit": st.column_config.NumberColumn(format="%.1f"),
                           "best": st.column_config.CheckboxColumn("best")},
        )
        st.caption(f"{t.n_folds}-fold cross-validation on {len(prepared.y_train):,} training postings; "
                   f"tuning took {t.seconds:.0f} s. The best setting was then refit on all training postings.")

st.success("Models are trained and flexing. Step 6 is the real exam: postings they've never seen.",
           icon=":material/check:")
st.page_link("app_pages/6_evaluate.py", label="Go to Step 6: Evaluate", icon=":material/arrow_forward:")
