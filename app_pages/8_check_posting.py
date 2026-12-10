"""Step 8: check one posting or recruiter message and explain the result in plain language."""

from pathlib import Path

import streamlit as st

from src import assistant, cats, check, state, ui

st.title("Step 8: Check a posting")
ui.tagline("The vibe check. Is this job real, or is it giving scam? 💅")
trained = state.require_trained()
prepared = state.get_prepared()
df = state.get_data()
chosen = state.get_chosen()
if chosen is None or chosen["model"] not in trained:
    cats.blocked("Almost there! Choose a model and a cutoff in **Step 6: Evaluate** first.", "company_future")
    st.page_link("app_pages/6_evaluate.py", label="Go to Step 6: Evaluate", icon=":material/fact_check:")
    st.stop()
model = trained[chosen["model"]].model

api_key = assistant.get_api_key(st.secrets)  # None when no key is configured (handled inside)
st.markdown(
    f"Got a posting that seems too good to be true? Paste it, or a message from a \"recruiter\". JobShield uses **{chosen['model']}** with the "
    f"cutoff from step 6 ({chosen['cutoff']:.2f}). Results are **risk indicators, not a verdict**; "
    "nothing you paste is saved."
)
mode = st.radio("What are you checking?", ["Job posting", "Recruiter message"], horizontal=True)
genz = True  # Gen Z wording and cats are always on

# The mascot under each result in Gen Z mode (shown only if the file is in the repo).
ASSETS = Path(__file__).resolve().parent.parent / "assets"
VIBE_IMAGES = {"High risk": ASSETS / "vibe_high.png", "Medium risk": ASSETS / "vibe_medium.png",
               "Low risk": ASSETS / "vibe_low.png"}


def _vibe_extras(tier: str) -> None:
    """Under the result card: the Gen Z mascot for this tier, and the 'not a verdict' reminder."""
    if genz and VIBE_IMAGES[tier].exists():
        cats.show_centered(VIBE_IMAGES[tier].stem, width=220)
    st.markdown("<p style='text-align:center;opacity:0.6;font-size:0.875rem'>"
                "Risk indicators, not a verdict. JobShield can be wrong; always verify the company yourself.</p>",
                unsafe_allow_html=True)

FIELD_KEYS = {f: f"chk_{f}" for f in check.POSTING_FIELDS}
for f, k in FIELD_KEYS.items():
    st.session_state.setdefault(k, 0 if f in ("telecommuting", "has_company_logo", "has_questions") else "")
st.session_state.setdefault("chk_message", "")


def _load_sample(name: str) -> None:
    for f, v in check.SAMPLES[name].items():
        st.session_state[FIELD_KEYS[f]] = v


def _new_result(kind: str, **result) -> None:
    """Remember a fresh check, and start a fresh AI explanation and chat for it."""
    st.session_state["chk_last"] = {"kind": kind, **result}
    st.session_state.pop("chk_ai", None)
    st.session_state["chk_chat"] = []


def _load_message() -> None:
    st.session_state["chk_message"] = check.SAMPLE_MESSAGE


def _explain(kind: str, text: str, verdict, flags, similar) -> None:
    facts = assistant.build_facts(kind, text, verdict, flags, similar)
    if api_key:
        try:
            model_name = assistant.get_model(st.secrets)
            written = st.session_state.get("chk_ai")
            if written is None:  # once per check, so chatting doesn't rewrite it
                with cats.waiting("The AI assistant is cooking up an explanation...", "got_this"):
                    written = assistant.explain(facts, api_key, model_name)
                st.session_state["chk_ai"] = written
            _ai_bubble(written, model_name, _ai_cat(verdict, flags), facts)
            return
        except Exception as err:
            cats.blocked(f"The AI assistant couldn't respond ({type(err).__name__}). "
                         "Showing a plain explanation.", "sweating")
    st.subheader("Explanation, in plain English")
    st.markdown(assistant.offline_explanation(kind, verdict, flags))


# A speech bubble under the cat, its tail pointing up at it. Keyed containers get a
# .st-key-<key> class, so the bubble keeps normal markdown (lists, bold) inside.
_BUBBLE_CSS = """<style>
.st-key-ai_bubble { background: rgba(42,120,214,0.10); border-radius: 16px; padding: 14px 20px;
  position: relative; margin-top: 14px; }
.st-key-ai_bubble::before { content: ""; position: absolute; top: -14px; left: calc(50% - 12px);
  border-left: 12px solid transparent; border-right: 12px solid transparent;
  border-bottom: 14px solid rgba(42,120,214,0.10); }
</style>"""


def _ai_cat(verdict, flags) -> str:
    """Which cat delivers the AI's take: sad when it looks fake, happy when it looks fine.
    Recruiter messages have no model score, so the number of warning signs decides."""
    if verdict is not None:
        return {"High risk": "ai_high", "Medium risk": "ai_medium"}.get(verdict.tier, "ai_low")
    n = len(flags or [])
    return "ai_high" if n >= 2 else "ai_medium" if n == 1 else "ai_low"


def _ai_bubble(written: str, model_name: str, cat: str = "mascot", facts: str = "") -> None:
    """The AI's explanation in its own section: the cat on top, what it says below."""
    st.markdown(_BUBBLE_CSS, unsafe_allow_html=True)
    st.subheader(":material/auto_awesome: The AI's take")
    with st.container(border=True):
        cats.show_centered(cat, width=170)
        st.markdown(f"<p style='text-align:center;opacity:0.6;font-size:0.875rem;margin:0'>"
                    f"Live from OpenAI {model_name}</p>", unsafe_allow_html=True)
        with st.container(key="ai_bubble"):
            st.markdown(written)
        st.caption("Written by an AI model from the facts above. It can make mistakes.")
        _ai_chat(facts, written, model_name, cat)


def _ai_chat(facts: str, written: str, model_name: str, cat: str) -> None:
    """Follow-up questions about this posting, answered by the same cat."""
    st.markdown("**:material/forum: Ask the cat about this posting**")
    history = st.session_state.setdefault("chk_chat", [])
    cat_avatar = str(cats.path(cat)) if cats.path(cat).exists() else ":material/smart_toy:"
    for m in history:
        with st.chat_message(m["role"], avatar=cat_avatar if m["role"] == "assistant" else ":material/person:"):
            st.markdown(m["content"])
    new_turn = st.container()  # the new question and answer appear here, above the input
    question = st.chat_input("e.g. What should I reply to them?", key="chk_chat_input", max_chars=500)
    if not question:
        return
    with new_turn:
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(question)
        with st.chat_message("assistant", avatar=cat_avatar):
            try:
                with st.spinner("The cat is thinking..."):
                    answer = assistant.chat(facts, written, history + [{"role": "user", "content": question}],
                                            api_key, model_name)
            except Exception as err:
                st.markdown(f"Sorry, I couldn't answer that one ({type(err).__name__}). Try again in a moment.")
                return
            st.markdown(answer)
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def _flag_table(flags: list[dict]) -> None:
    st.subheader("Warning signs from FTC and BBB guidance 🚩")
    if not flags:
        st.markdown(":material/check_circle: None of the common warning signs appear. Clean record.")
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
        with cats.waiting("Running the vibe check... 🔍", "human_bean"):
            verdict = check.check_posting(model, prepared, fields, chosen["cutoff"])
            flags = check.red_flags(text + " " + str(fields.get("salary_range") or ""))
            similar = check.similar_known(prepared, df, text)
        _new_result("Job posting", text=text, verdict=verdict, flags=flags, similar=similar)

    # Shown from the stored result, so it stays on screen while you chat with the cat.
    last = st.session_state.get("chk_last")
    if last and last["kind"] == "Job posting":
        text, verdict, flags, similar = last["text"], last["verdict"], last["flags"], last["similar"]
        st.divider()
        facts = (f"Trust score · scam probability {verdict.probability:.0%}. High risk at "
                 f"{verdict.cutoff:.0%} or more (the step 6 cutoff), Medium from {verdict.cutoff / 2:.0%}.")
        if genz:
            vibe, tip = ui.GENZ_POSTING[verdict.tier]
            headline, detail = vibe, f"{tip}<br><b>{verdict.tier}</b> · {facts}"
        else:
            headline, detail = verdict.tier, facts
        ui.result_card(big=str(verdict.trust_score), out_of="/100", headline=headline, detail=detail,
                       colour=ui.RISK_COLOURS[verdict.tier], fill=verdict.trust_score / 100)
        _vibe_extras(verdict.tier)

        st.subheader("Why (the receipts 🧾)")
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
        with cats.waiting("Comparing it with known scams... 🔍", "human_bean"):
            similar = check.similar_known(prepared, df, text)
        _new_result("Recruiter message", text=text, verdict=None, flags=check.red_flags(text), similar=similar)

    last = st.session_state.get("chk_last")
    if last and last["kind"] == "Recruiter message":
        text, flags, similar = last["text"], last["flags"], last["similar"]
        st.divider()
        st.info(
            "Messages get no model score: the model was trained on full job postings, and a short message "
            "has no company profile, logo or requirements, so it would look riskier than it is. JobShield "
            "checks the warning signs instead.",
            icon=":material/info:",
        )
        n, total = len(flags), len(check.RED_FLAG_RULES)
        tier = "High risk" if n >= 3 else "Medium risk" if n >= 1 else "Low risk"
        facts = "Warning signs from FTC and BBB guidance found in this message."
        if genz:
            vibe, tip = ui.GENZ_MESSAGE[tier]
            headline, detail = vibe, f"{tip}<br><b>{tier} message</b> · {facts}"
        else:
            headline, detail = f"{tier} message", facts
        ui.result_card(big=str(n), out_of=f"/{total}", headline=headline, detail=detail,
                       colour=ui.RISK_COLOURS[tier], fill=n / total)
        _vibe_extras(tier)
        _similar(similar)
        _flag_table(flags)
        _explain("Recruiter message", text, None, flags, similar)

with st.expander("What to do next, whatever the vibe"):
    st.markdown(
        "- Find the company's website yourself (not through links in the posting) and confirm the job there.\n"
        "- Never pay for a job, training, equipment, or inventory and never deposit a check and send money back.\n"
        "- Don't share your SSN, bank details or ID until you have a verified offer.\n"
        "- Report job scams at **ReportFraud.ftc.gov** and to the job site where you saw the posting."
    )
