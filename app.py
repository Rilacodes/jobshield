"""JobShield: an ML toolbox that helps career advisors detect job-posting scams.

Run with:  streamlit run app.py
"""

import streamlit as st

from src import cats, state, ui

st.set_page_config(page_title="JobShield", page_icon=":material/shield:", layout="wide")
state.init()
cats.center_spinners()

pages = [
    st.Page("app_pages/1_upload.py", title="1. Upload", icon=":material/upload:", default=True),
    st.Page("app_pages/2_define_problem.py", title="2. Define problem", icon=":material/flag:"),
    st.Page("app_pages/3_explore.py", title="3. Explore", icon=":material/query_stats:"),
    st.Page("app_pages/4_prepare.py", title="4. Prepare", icon=":material/tune:"),
    st.Page("app_pages/5_model.py", title="5. Model & tune", icon=":material/model_training:"),
    st.Page("app_pages/6_evaluate.py", title="6. Evaluate", icon=":material/fact_check:"),
    st.Page("app_pages/7_interpret.py", title="7. Interpret", icon=":material/lightbulb:"),
    st.Page("app_pages/8_check_posting.py", title="8. Check a posting", icon=":material/verified_user:"),
]

with st.sidebar:
    st.markdown("## :material/shield: JobShield")
    st.caption("Is this job real? Spot job-posting scams with machine learning.")
ui.theme_switcher()  # before the page runs, so it shows even when a step stops early

nav = st.navigation(pages)
nav.run()
# After the page runs, so the sidebar reflects data the page just loaded.
ui.data_status()
ui.workflow_progress()
