"""Step 2: choose what to predict and see why accuracy misleads on rare scams."""

import streamlit as st

from src import problem, state, ui

st.title("Step 2: Define the problem")
ui.tagline("Every good mystery needs a question. Ours: scam or legit? 🕵️", cat="got_this")
df = state.require_data()

st.markdown(
    "Tell JobShield what to predict. The **target** is the yes/no column the model learns from (its answer key): "
    "for EMSCAD, `fraudulent` is 1 for a scam posting and 0 for a real one."
)

candidates = problem.candidate_targets(df)
if not candidates:
    st.error(
        "No column has exactly two values, so there is nothing to predict as yes/no. "
        "JobShield needs a label column such as `fraudulent` (1 = scam, 0 = real)."
    )
    st.stop()

current = state.get_target()
target = st.selectbox(
    "Target column (what to predict)",
    candidates,
    index=candidates.index(current) if current in candidates else 0,
    help="Only columns with exactly two different values are listed.",
)

y = df[target]
values = problem.class_values(y)
guess = state.get_positive() if current == target and state.get_positive() in values else problem.default_positive(y)
positive = st.radio(
    "Which value means **scam**?",
    values,
    index=values.index(guess),
    horizontal=True,
    format_func=str,
)
state.set_problem(target, positive)
negative = next(v for v in values if v != positive)

s = problem.summarize_problem(y, positive)

st.divider()
st.subheader("The problem in one sentence (no essay required)")
st.markdown(
    f"Using each posting's text and details, predict whether **`{target}` = {positive}** "
    f"(scam) or **{negative}** (real)."
)

st.subheader("How rare are scams? Rare enough to be sneaky")
c1, c2, c3 = st.columns(3)
c1.metric("Scam postings", f"{s.n_positive:,}")
c2.metric("Real postings", f"{s.n_negative:,}")
c3.metric("Share that are scams", f"{s.positive_share:.1%}")

if s.n_missing_target:
    st.warning(
        f"{s.n_missing_target:,} rows have no value in `{target}`. They can't be used to train "
        "or test the model and will be dropped in step 4."
    )

level = problem.imbalance_level(s.positive_share)
st.subheader("Why accuracy is lying to you")
if level == "balanced":
    st.markdown(
        "The two classes are fairly balanced here, so accuracy is a reasonable first check. "
        "Step 6 still reports AUC and recall."
    )
else:
    majority = "scam" if s.majority_is_positive else "real"
    st.markdown(
        f"Imagine a lazy model that labels **every** posting as {majority}. "
        f"It never reads a single word (relatable), yet:"
    )
    b1, b2 = st.columns(2)
    b1.metric("Its accuracy", f"{s.baseline_accuracy:.1%}")
    b2.metric("Scams it catches (recall)", f"{s.baseline_recall:.0%}")
    st.info(
        f"Class imbalance is **{level}**: a model can look {s.baseline_accuracy:.0%} accurate and "
        "still be useless. So JobShield judges models by:\n"
        "- **Recall:** of all real scams, how many did we catch?\n"
        "- **Precision:** of the postings we flagged, how many were really scams?\n"
        "- **AUC:** how well the model ranks scams above real postings, with no cutoff needed.\n\n"
        "Step 6 also lets you set the cutoff by cost: a missed scam (the FTC's median reported "
        "loss is about $2,000) versus a real job wrongly flagged.",
        icon=":material/lightbulb:",
    )
    st.caption(
        f"The models in step 5 will use class weights so the rare class still counts. "
        f"Any model must beat {s.baseline_accuracy:.1%} accuracy *and* catch scams to be worth using."
    )

st.success(f"Saved: target `{target}`, scam = {positive}. Case opened; on to step 3.", icon=":material/check:")
st.page_link("app_pages/3_explore.py", label="Go to Step 3: Explore", icon=":material/arrow_forward:")
