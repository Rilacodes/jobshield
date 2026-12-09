"""Step 6: test the models on postings they have never seen, and choose a cutoff by cost."""

import numpy as np
import pandas as pd
import streamlit as st

from src import cats, ui
from src import charts, evaluate, models, state

st.title("Step 6: Evaluate")
ui.tagline("The final exam. No cheat sheets, no retakes. 📝", cat="sweating")
trained = state.require_trained()
prepared = state.get_prepared()
y_test = prepared.y_test

st.markdown(
    f"Now each model meets the **{len(y_test):,} test postings** set aside in step 4, which no model "
    "and no tuning step has seen. Moment of truth: this is the honest preview of how JobShield will do on new postings."
)


@st.cache_data(show_spinner=False, max_entries=1)
def _test_scores(_trained: dict, key: tuple) -> dict:
    return {name: evaluate.scam_probability(t.model, prepared.X_test) for name, t in _trained.items()}


score_key = tuple((n, id(t.model)) for n, t in trained.items())
with cats.first_time(f"test_scores::{score_key}", "Grading every model on the test postings... 📝", "sweating"):
    scores = _test_scores(trained, score_key)
order = [n for n in models.SPECS if n in scores] + [n for n in scores if n not in models.SPECS]

# --- 1. Cutoff-free comparison -----------------------------------------------
st.header("1. How well each model ranks scams")
table = evaluate.test_table(scores, y_test, {n: t.cv_auc for n, t in trained.items()})
top = table.iloc[0]
st.markdown(
    f"**{top['model']}** ranks scams best on the test set: **AUC {top['test AUC']:.3f}**. "
    "These scores need no cutoff, so they compare the models fairly."
)
gaps = (table["CV AUC (step 5)"] - table["test AUC"]).abs()
if gaps.max() < 0.02:
    st.caption(
        "Each model's test AUC is within 0.02 of its cross-validated AUC from step 5, a sign the "
        "models aren't overfitting the training postings."
    )
else:
    worst = table.iloc[int(gaps.idxmax())]
    st.warning(
        f"{worst['model']}'s test AUC ({worst['test AUC']:.3f}) differs from its CV AUC "
        f"({worst['CV AUC (step 5)']:.3f}) by more than 0.02. It may be overfitting.",
        icon=":material/warning:",
    )

roc = pd.concat([evaluate.roc_points(y_test, scores[n]).assign(model=n) for n in order], ignore_index=True)
st.altair_chart(charts.roc_lines(roc, "model", order), width="stretch")
st.caption(
    "Each curve shows the trade-off as the cutoff moves: further up means more scams caught, further "
    "left means fewer real postings flagged. The dashed diagonal is a coin flip (AUC 0.5). Hug the top-left corner."
)
with st.expander("Show as a table, with what each score means"):
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4f")
                                for c in table.columns if c != "model"})
    st.markdown(
        "- **AUC:** chance a random scam gets a higher score than a random real posting.\n"
        "- **PR AUC:** average precision across all recall levels. It focuses on the rare scams, so "
        f"guessing scores only about {y_test.mean():.3f} here, not 0.5.\n"
        "- **Log loss:** how far the probabilities are from the truth; lower is better.\n"
        "- **CV AUC:** the step 5 estimate, shown so you can spot overfitting."
    )

# --- 2. Choose a model and a cutoff by cost ------------------------------------
st.header("2. Choose a model and a cutoff: where do we draw the line?")
st.markdown(
    "To use a model, JobShield needs a **cutoff**: postings with a scam probability at or above it get "
    "flagged. A low cutoff catches more scams but flags more real jobs. The right cutoff depends on "
    "what each mistake costs."
)
chosen = state.get_chosen() or {}
best_cv = max(trained, key=lambda n: trained[n].cv_auc)
names = list(order)
c1, c2, c3 = st.columns([2, 1, 1])
model_name = c1.selectbox(
    "Model to use", names, index=names.index(chosen.get("model", best_cv)) if chosen.get("model", best_cv) in names else 0,
    help="Defaults to the best model from cross-validation (step 5). Picking the model by test score "
         "would make the test result look better than it really is.",
)
cost_missed = c2.number_input("Cost of a missed scam ($)", min_value=1, max_value=100_000,
                              value=int(chosen.get("cost_missed", 2000)), step=100,
                              help="The FTC's median reported loss to job scams was about $2,000 per victim.")
cost_fa = c3.number_input("Cost of flagging a real job ($)", min_value=1, max_value=100_000,
                          value=int(chosen.get("cost_false_alarm", 100)), step=10,
                          help="For example, an advisor's time to double-check it, or a student skipping a real job.")

oof = state.get_oof(model_name)
if oof is None:
    with cats.waiting(f"Brewing out-of-fold predictions for {model_name}... ☕", "human_bean"):
        oof = evaluate.out_of_fold_probability(trained[model_name].model, prepared.X_train, prepared.y_train,
                                               groups=prepared.train_groups)
    state.set_oof(model_name, oof)

suggested = evaluate.best_cutoff(prepared.y_train, oof, cost_missed, cost_fa)
st.markdown(
    f"At ${cost_missed:,} per missed scam and ${cost_fa:,} per flagged real job, the cheapest cutoff for "
    f"**{model_name}** is **{suggested:.2f}**. JobShield found it with *out-of-fold* predictions on the "
    "training postings (each scored by a model that didn't see it), so the test set below stays untouched."
)
curve = evaluate.cost_curve(prepared.y_train, oof, cost_missed, cost_fa)
override = st.toggle("Set the cutoff myself", value=False)
cutoff = st.slider("Cutoff", 0.01, 0.99, suggested, 0.01) if override else suggested
st.altair_chart(charts.cost_by_cutoff(curve, cutoff), width="stretch")
st.caption("Total cost on the training postings (out-of-fold) at each cutoff. Hover for scams caught and flags.")
state.set_chosen(model_name, cutoff, cost_missed, cost_fa)

# --- 3. Test results at that cutoff ----------------------------------------
st.header("3. Results on the test postings: the report card 📝")
r = evaluate.at_cutoff(y_test, scores[model_name], cutoff)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Scams caught (recall)", f"{r.recall:.1%}", help=f"{r.tp} of {r.tp + r.fn} test scams")
m2.metric("Flags that are scams (precision)", f"{r.precision:.1%}", help=f"{r.tp} of {r.flagged} flagged")
m3.metric("F1", f"{r.f1:.3f}", help="Balances recall and precision (their harmonic mean).")
m4.metric("Accuracy", f"{r.accuracy:.1%}", help="Shown for completeness; misleading with rare scams (step 2).")

st.markdown(
    f"Out of {len(y_test):,} test postings, **{model_name}** at cutoff {cutoff:.2f} flags **{r.flagged:,}**. "
    f"It catches **{r.tp} of {r.tp + r.fn} scams** and wrongly flags **{r.fp} real postings** "
    f"({r.fp / max(r.fp + r.tn, 1):.1%} of them)."
)
cm = pd.DataFrame(
    {"Flagged as scam": [r.tp, r.fp], "Passed as real": [r.fn, r.tn]},
    index=["Actually a scam", "Actually real"],
)
st.dataframe(cm, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="localized") for c in cm.columns})
st.caption("Confusion matrix. Top-left: scams caught. Top-right: scams missed. Bottom-left: false alarms.")

base = evaluate.baselines(y_test, cost_missed, cost_fa)
total = r.cost(cost_missed, cost_fa)
k1, k2, k3 = st.columns(3)
k1.metric("Cost with this model", f"${total:,.0f}")
k2.metric("Cost if nothing is flagged", f"${base['flag nothing']:,.0f}")
k3.metric("Cost if everything is flagged", f"${base['flag everything']:,.0f}")
if total < min(base.values()):
    saved = min(base.values()) - total
    st.caption(f"On these {len(y_test):,} test postings the model saves ${saved:,.0f} compared with the "
               "better of the two lazy policies, using your cost settings. Money talks.")

cheers_pic, saved_msg = st.columns([1, 6], vertical_alignment="center")
with cheers_pic:
    cats.show("cheers", 110)
saved_msg.info(f"Saved: **{model_name}** with cutoff **{cutoff:.2f}**. Steps 7 and 8 use this choice.",
               icon=":material/check:")

# --- 4. Optional stress test -------------------------------------------------
with st.expander("Optional: stress-test on newer postings"):
    st.markdown(
        "EMSCAD's postings are from 2012–2014. Upload a CSV of recent postings with the same columns "
        f"and a `{prepared.target}` label (for example, scams from FTC and BBB alerts plus real postings "
        "from employer career pages) to see whether the model still works. Use it for testing only."
    )
    stress = st.file_uploader("Stress-test CSV", type=["csv"], key="stress")
    if stress is not None:
        from src import data as data_mod

        try:
            sdf = data_mod.read_csv_bytes(stress.getvalue())
            if prepared.target not in sdf.columns:
                st.error(f"The file needs a `{prepared.target}` column.")
            else:
                sdf = sdf[sdf[prepared.target].notna()]
                sy = (sdf[prepared.target] == prepared.positive).astype(int).to_numpy()
                sp = evaluate.scam_probability(trained[model_name].model, prepared.transform_new(sdf))
                sr = evaluate.at_cutoff(sy, sp, cutoff)
                s1, s2, s3 = st.columns(3)
                s1.metric("Postings", f"{len(sy):,}")
                s2.metric("Scams caught (recall)", f"{sr.recall:.1%}", help=f"{sr.tp} of {sr.tp + sr.fn}")
                s3.metric("Flags that are scams", f"{sr.precision:.1%}", help=f"{sr.tp} of {sr.flagged}")
                if len(np.unique(sy)) == 2:
                    st.caption(f"AUC on the stress test: {evaluate.cutoff_free_metrics(sy, sp)['AUC']:.3f} "
                               f"(test set: {table.set_index('model').loc[model_name, 'test AUC']:.3f}).")
        except Exception as err:
            st.error(f"Could not score that file: {err}")

st.page_link("app_pages/7_interpret.py", label="Go to Step 7: Interpret", icon=":material/arrow_forward:")
