"""Step 8: check one posting or recruiter message and explain the result in plain language."""

import streamlit as st

from src import assistant, check, state

st.title("Step 8: Check a posting")
trained = state.require_trained()
prepared = state.get_prepared()
df = state.get_data()
chosen = state.get_chosen()
if chosen is None or chosen["model"] not in trained:
    st.info("Choose a model and a cutoff in **Step 6: Evaluate** first.")
    st.page_link("app_pages/6_evaluate.py", label="Go to Step 6: Evaluate", icon=":material/fact_check:")
    st.stop()
model = trained[chosen["model"]].model

api_key = assistant.get_api_key(st.secrets)  # None when no key is configured (handled inside)
st.markdown(
    f"Paste a job posting or a message from a \"recruiter\". JobShield uses **{chosen['model']}** with the "
    f"cutoff from step 6 ({chosen['cutoff']:.2f}). Results are **risk indicators, not a verdict**; "
    "nothing you paste is saved."
)
st.caption("AI assistant: " + ("on" if api_key else
           "off. Add the class OpenAI key to `.streamlit/secrets.toml` to turn it on "
           "(see `.streamlit/secrets.toml.example`). A plain explanation is shown instead."))

mode = st.radio("What are you checking?", ["Job posting", "Recruiter message"], horizontal=True)

FIELD_KEYS = {f: f"chk_{f}" for f in check.POSTING_FIELDS}
for f, k in FIELD_KEYS.items():
    st.session_state.setdefault(k, 0 if f in ("telecommuting", "has_company_logo", "has_questions") else "")
st.session_state.setdefault("chk_message", "")


def _load_sample(name: str) -> None:
    for f, v in check.SAMPLES[name].items():
        st.session_state[FIELD_KEYS[f]] = v


def _load_message() -> None:
    st.session_state["chk_message"] = check.SAMPLE_MESSAGE


def _explain(kind: str, text: str, verdict, flags, similar) -> None:
    st.subheader("Explanation")
    facts = assistant.build_facts(kind, text, verdict, flags, similar)
    if api_key:
        try:
            with st.spinner("The AI assistant is writing an explanation..."):
                st.markdown(assistant.explain(facts, api_key, assistant.get_model(st.secrets)))
            st.caption("Written by an AI model from the facts above. It can make mistakes.")
            return
        except Exception as err:
            st.warning(f"The AI assistant couldn't respond ({type(err).__name__}). Showing a plain explanation.")
    st.markdown(assistant.offline_explanation(kind, verdict, flags))


def _flag_table(flags: list[dict]) -> None:
    st.subheader("Warning signs from FTC and BBB guidance")
    if not flags:
        st.markdown(":material/check_circle: None of the common warning signs appear.")
    else:
        for f in flags:
            st.markdown(f":material/warning: **{f['warning sign']}.** {f['why it matters']}  \n"
                        f"<span style='color: var(--text-color); opacity: 0.7; font-size: 0.9em'>"
                        f"Found: {f['found']}</span>", unsafe_allow_html=True)


def _similar(similar: dict) -> None:
    if similar.get("scam"):
        s, r = similar["scam"][0], (similar.get("real") or [{}])[0]
        st.caption(
            f"Most similar known scam in the training data: \"{s['title']}\" (wording similarity "
            f"{s['similarity']:.0%}). Most similar real posting: \"{r.get('title', '')}\" "
            f"({r.get('similarity', 0):.0%})."
        )


if mode == "Job posting":
    s1, s2, _ = st.columns([1, 1, 2])
    s1.button("Try a suspicious sample", on_click=_load_sample, args=("Suspicious: remote data entry",))
    s2.button("Try a typical sample", on_click=_load_sample, args=("Typical: software engineer",))
    with st.form("posting"):
        st.text_input("Job title", key=FIELD_KEYS["title"])
        c1, c2 = st.columns(2)
        c1.text_input("Location (country, state, city)", key=FIELD_KEYS["location"],
                      help="As in EMSCAD, e.g. \"US, KS, Lawrence\".")
        c2.text_input("Salary range", key=FIELD_KEYS["salary_range"], help="Leave blank if not listed.")
        st.text_area("Company profile", key=FIELD_KEYS["company_profile"], height=80,
                     help="The 'About us' text. Leave blank if the posting has none.")
        st.text_area("Job description", key=FIELD_KEYS["description"], height=140)
        st.text_area("Requirements", key=FIELD_KEYS["requirements"], height=80)
        st.text_area("Benefits", key=FIELD_KEYS["benefits"], height=60)
        c3, c4, c5 = st.columns(3)
        c3.text_input("Employment type", key=FIELD_KEYS["employment_type"], help="e.g. Full-time, Part-time")
        c4.text_input("Job function", key=FIELD_KEYS["function"], help="e.g. Administrative, Engineering")
        c5.text_input("Industry", key=FIELD_KEYS["industry"], help="e.g. Computer Software")
        c6, c7, c8 = st.columns(3)
        c6.checkbox("Company logo shown", key=FIELD_KEYS["has_company_logo"])
        c7.checkbox("Has screening questions", key=FIELD_KEYS["has_questions"])
        c8.checkbox("Remote work", key=FIELD_KEYS["telecommuting"])
        go = st.form_submit_button("Check this posting", type="primary")

    if go:
        fields = {f: st.session_state[k] for f, k in FIELD_KEYS.items()}
        text = check.all_text(fields)
        if not text.strip():
            st.error("Paste at least a title or a description.")
            st.stop()
        verdict = check.check_posting(model, prepared, fields, chosen["cutoff"])
        flags = check.red_flags(text + " " + str(fields.get("salary_range") or ""))
        similar = check.similar_known(prepared, df, text)

        st.divider()
        colour = {"High risk": "red", "Medium risk": "orange", "Low risk": "green"}[verdict.tier]
        icon = {"High risk": ":material/gpp_bad:", "Medium risk": ":material/gpp_maybe:",
                "Low risk": ":material/verified_user:"}[verdict.tier]
        m1, m2, m3 = st.columns(3)
        m1.metric("Trust score", f"{verdict.trust_score}/100", help="100 minus the scam probability, in %.")
        m2.markdown(f"**Risk tier**\n\n:{colour}-badge[{icon} {verdict.tier}]")
        m3.metric("Scam probability", f"{verdict.probability:.0%}",
                  help=f"High risk at or above the step 6 cutoff ({verdict.cutoff:.0%}); "
                       f"Medium from half of it ({verdict.cutoff / 2:.0%}).")

        st.subheader("Why")
        r1, r2 = st.columns(2)
        with r1:
            st.markdown("**Raised the risk**")
            st.markdown("\n".join(f"- {r['reason']} ({r['strength'].lower()})" for r in verdict.reasons_up)
                        or "- Nothing notable")
        with r2:
            st.markdown("**Lowered the risk**")
            st.markdown("\n".join(f"- {r['reason']} ({r['strength'].lower()})" for r in verdict.reasons_down)
                        or "- Nothing notable")
        st.caption("Each reason is what changed when that piece of information was set to neutral. "
                   "The model learned these patterns from 2012-2014 postings.")
        _similar(similar)
        _flag_table(flags)
        _explain("Job posting", text, verdict, flags, similar)

else:
    st.button("Try a sample message", on_click=_load_message)
    with st.form("message"):
        st.text_area("Recruiter message (email, text or chat)", key="chk_message", height=160)
        go = st.form_submit_button("Check this message", type="primary")
    if go:
        text = st.session_state["chk_message"]
        if not text.strip():
            st.error("Paste a message first.")
            st.stop()
        st.divider()
        st.info(
            "Messages get no model score: the model was trained on full job postings, and a short message "
            "has no company profile, logo or requirements, so it would look riskier than it is. JobShield "
            "checks the warning signs instead.",
            icon=":material/info:",
        )
        flags = check.red_flags(text)
        n = len(flags)
        level = "red" if n >= 3 else "orange" if n >= 1 else "green"
        st.markdown(f"**Warning signs found:** :{level}-badge[{n} of {len(check.RED_FLAG_RULES)}]")
        similar = check.similar_known(prepared, df, text)
        _similar(similar)
        _flag_table(flags)
        _explain("Recruiter message", text, None, flags, similar)

with st.expander("What to do next, whatever the result"):
    st.markdown(
        "- Find the company's website yourself (not through links in the posting) and confirm the job there.\n"
        "- Never pay for a job, training or equipment, and never deposit a check and send money back.\n"
        "- Don't share your SSN, bank details or ID until you have a verified offer.\n"
        "- Report job scams at **ReportFraud.ftc.gov** and to the job site where you saw the posting."
    )
