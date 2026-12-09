"""Step 1: load job-posting data and preview it."""

from pathlib import Path

import streamlit as st

from src import cats
from src import data, state, ui

st.title("Step 1: Upload data")
ui.tagline("No data, no detective work. Let's feed the cat. 🐟")
MASCOT = Path(__file__).resolve().parent.parent / "assets" / "mascot.png"
pitch_col, mascot_col = st.columns([5, 1], vertical_alignment="center")
pitch_col.markdown("##### Is this job real? JobShield scores job postings for scam risk and explains why, "
                   "so career advisors can screen postings without being machine learning experts.")
if MASCOT.exists():
    mascot_col.image(str(MASCOT), width=140)
k1, k2, k3 = st.columns(3)
k1.metric("Job-scam reports to the FTC, 2024", "105,000+", border=True)
k2.metric("Reported losses, 2024", "$513M+", border=True)
k3.metric("Median loss per victim, Q4 2025", "$2,000", border=True)
st.caption("Sources: FTC Consumer Sentinel; median loss from KJRH, citing FTC data.")
st.divider()
st.markdown(
    "Load a table of job postings, one row per posting. Bring your own CSV, or borrow ours: the "
    "**EMSCAD** sample, 17,880 real postings from 2012–2014, with 866 of them caught red-handed as scams "
    "(University of the Aegean)."
)

source = st.radio(
    "Data source",
    ["Use the EMSCAD sample", "Upload my own CSV"],
    horizontal=True,
    label_visibility="collapsed",
)

if source == "Use the EMSCAD sample":
    if data.sample_available():
        if st.button("Load the EMSCAD sample", type="primary"):
            with cats.waiting("Herding 17,880 postings into one place...", "ready"):
                state.set_data(data.load_sample(), "EMSCAD sample")
    else:
        st.warning(
            f"The sample file `data/{data.SAMPLE_FILENAME}` is not in this copy of the app. "
            "See `data/README.md` for where to download it, or upload a CSV instead.",
            icon=":material/warning:",
        )
else:
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is not None and uploaded.name != state.get_source():
        try:
            state.set_data(data.read_csv_bytes(uploaded.getvalue()), uploaded.name)
        except Exception as err:  # show any parsing problem to the user, not a traceback
            st.error(f"Could not read {uploaded.name}: {err}")

if not state.has_data():
    st.stop()

df = state.get_data()
summary = data.summarize(df)

st.divider()
st.subheader(f"Sneak peek: {state.get_source()}")

c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{summary.n_rows:,}")
c2.metric("Columns", f"{summary.n_cols:,}")
c3.metric("Missing cells", f"{summary.missing_cells:,}")
c3.caption(f"{summary.missing_share:.1%} of all cells")

st.dataframe(df.head(20), width="stretch")

if summary.class_balance is not None:
    st.markdown(f"**Target column `{data.TARGET_COLUMN}` found.** Share of each class:")
    st.dataframe(summary.class_balance, hide_index=True)
    minority = summary.class_balance["share %"].min()
    if minority < 20:
        st.caption(
            f"The smaller class is only {minority}% of rows, so accuracy will be misleading (a model that trusts everyone would still look smart). "
            "Step 6 uses AUC, recall and a cost-based cutoff instead."
        )

if summary.likely_id_columns:
    cols = ", ".join(f"`{c}`" for c in summary.likely_id_columns)
    st.info(
        f"{cols} looks like a row ID (unique for every row). IDs are name tags: they say who, "
        "not whether they're shady. Drop them before modeling in step 4.",
        icon=":material/info:",
    )

left, right = st.columns(2)
with left:
    st.markdown("**Missing values by column** (who ghosted us)")
    if summary.missing_by_column.empty:
        st.caption("No missing values.")
    else:
        st.dataframe(summary.missing_by_column, hide_index=True, width="stretch")
with right:
    st.markdown("**Column types** (meet the cast)")
    st.dataframe(summary.column_types, hide_index=True, width="stretch")

next_col, clear_col, _ = st.columns([1, 1, 2])
with next_col:
    ui.next_step_button("app_pages/2_define_problem.py", "Go to Step 2: Define problem", key="next_step_2")
with clear_col:
    if st.button("Clear data and start over"):
        state.clear_data()
        st.rerun()
