"""Step 3: explore which posting traits go with scams."""

import pandas as pd
import streamlit as st

from src import cats, charts, explore, state, ui

st.title("Step 3: Explore")
ui.tagline("Time to snoop. What do scam postings have in common? 👀", cat="idle")
df, target, positive = state.require_problem()


@st.cache_data(show_spinner=False)
def _prepared(data: pd.DataFrame) -> pd.DataFrame:
    return explore.add_derived(data)


@st.cache_data(show_spinner=False)
def _phrases(data: pd.DataFrame, tgt: str, pos):
    return explore.phrase_table(data, tgt, pos)


with cats.first_time(f"explore_data::{id(df)}", "Snooping through all 17,880 postings for red flags...", "ready"):
    data = _prepared(df)
base = explore.overall_rate(data, target, positive)

st.markdown(
    f"Before building any model, let's people-watch the postings. Across all labeled "
    f"postings, **{base:.1%} are scams**: that is the dashed line on every chart. "
    f"A bar far past the line marks a trait that shows up much more often in scams."
)
st.caption("Correlation, not causation: a missing logo doesn't make a posting a scam. It just hangs out with them a lot.")

# --- 1. Red flags -------------------------------------------------------------
st.header("Red flags 🚩")
flags = explore.red_flag_table(data, target, positive)
if flags.empty:
    st.info("This dataset doesn't have the EMSCAD columns used for red flags "
            "(company logo, company profile, screening questions, salary, and so on).")
else:
    top = flags.iloc[0]
    st.markdown(
        f"Postings with **{top['red flag'].lower()}** are scams **{top['scam rate with flag']:.1%}** of the "
        f"time, about **{top['times as likely']:.1f}×** the overall rate "
        f"(versus {top['scam rate without flag']:.1%} for postings without it)."
    )
    st.altair_chart(
        charts.rate_bars(flags, "red flag", "scam rate with flag", base, count="postings with flag"),
        width="stretch",
    )
    with st.expander("Show as a table"):
        st.dataframe(
            flags,
            hide_index=True,
            width="stretch",
            column_config={
                "postings with flag": st.column_config.NumberColumn(format="%d"),
                "scam rate with flag": st.column_config.NumberColumn(format="percent"),
                "scam rate without flag": st.column_config.NumberColumn(format="percent"),
                "times as likely": st.column_config.NumberColumn(format="%.1f×"),
            },
        )

# --- 2. Scam rate by category -----------------------------------------------
st.header("Scam rate by category: which industries are sus")
cat_cols = explore.category_columns(data, target)
if not cat_cols:
    st.info("No category columns (like industry or job function) were found.")
else:
    c1, c2 = st.columns([2, 1])
    col = c1.selectbox("Break down by", cat_cols)
    min_count = c2.number_input(
        "Hide groups smaller than", min_value=5, max_value=1000, value=50, step=5,
        help="A scam rate from a handful of postings is mostly noise.",
    )
    by_cat = explore.rate_by_category(data, col, target, positive, min_count=int(min_count))
    if by_cat.empty:
        st.info(f"No `{col}` group has at least {min_count} postings. Lower the threshold.")
    else:
        lead = by_cat.iloc[0]
        st.markdown(
            f"Highest: **{lead['category']}**, where {lead['scam rate']:.1%} of "
            f"{int(lead['postings']):,} postings are scams. Showing the top {len(by_cat)} groups "
            f"with at least {min_count} postings."
        )
        st.altair_chart(
            charts.rate_bars(by_cat, "category", "scam rate", base, count="postings"),
            width="stretch",
        )
        with st.expander("Show as a table"):
            st.dataframe(
                by_cat, hide_index=True, width="stretch",
                column_config={"scam rate": st.column_config.NumberColumn(format="percent")},
            )

# --- 3. The words in the posting -------------------------------------------
st.header("The words in the posting: reading between the lines")
with cats.first_time(f"explore_phrases::{id(df)}::{target}", "Sniffing postings for scam phrases... 👃", "grinding"):
    phrases = _phrases(data, target, positive)
if phrases.empty:
    st.info("No text columns (title, description, requirements, benefits) were found.")
else:
    lead = phrases.iloc[0]
    st.markdown(
        f"Phrases often linked to job scams, searched in each posting's title, description, "
        f"requirements and benefits. **\"{lead['phrase']}\"** appears in "
        f"{lead['in scam postings']:.1%} of scam postings but only {lead['in real postings']:.1%} of real "
        f"ones; {lead['scam rate']:.1%} of postings that mention it are scams."
    )
    st.altair_chart(
        charts.rate_bars(phrases, "phrase", "scam rate", base, count="postings with phrase"),
        width="stretch",
    )
    weak = phrases[phrases["scam rate"] <= base]
    if not weak.empty:
        names = ", ".join(f'"{p}"' for p in weak["phrase"])
        st.caption(
            f"Myth busted: not every phrase from scam warnings holds up here. {names} "
            f"{'is' if len(weak) == 1 else 'are'} no more common in scams than in real postings."
        )
    with st.expander("Show as a table"):
        st.dataframe(
            phrases, hide_index=True, width="stretch",
            column_config={
                "in scam postings": st.column_config.NumberColumn(format="percent"),
                "in real postings": st.column_config.NumberColumn(format="percent"),
                "scam rate": st.column_config.NumberColumn(format="percent"),
            },
        )
    st.caption(
        "#EMAIL, #PHONE and #URL are placeholders the dataset's authors put where the original "
        "posting had an email address, phone number or link."
    )

if "description" in data.columns:
    lengths = explore.text_length_by_class(data, "description", target, positive)
    m1, m2 = st.columns(2)
    m1.metric("Typical scam description", f"{lengths['scam']:.0f} words")
    m2.metric("Typical real description", f"{lengths['real']:.0f} words")
    st.caption("Medians. Missing descriptions count as 0 words.")

# --- Still to build ----------------------------------------------------------
with st.expander("Still to build in this step (Data and NLP owner)"):
    st.markdown(
        "- Scam-type topics (topic modeling) to group scams into kinds such as data entry or reshipping\n"
        "- A word-level comparison; note that a few scam templates were posted many times, so "
        "remove duplicate postings first or the top words will be one company's boilerplate\n"
        "- FTC Consumer Sentinel trend chart: job-scam reports and losses, nationally and in Kansas "
        "(download from ftc.gov/exploredata into `data/`)\n"
        "- Pressure-tactic (urgency) score by class, once step 4 builds it"
    )

st.page_link("app_pages/4_prepare.py", label="Go to Step 4: Prepare", icon=":material/arrow_forward:")
