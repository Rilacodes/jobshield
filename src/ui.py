"""Small shared UI pieces so every step looks the same."""

from __future__ import annotations

import streamlit as st

from src import state


def data_status() -> None:
    """One line in the sidebar showing what data is loaded."""
    with st.sidebar:
        if state.has_data():
            df = state.get_data()
            st.caption(f"Data: **{state.get_source()}** · {len(df):,} rows")
        else:
            st.caption("No data loaded yet")


def placeholder(step: int, title: str, owner: str, goal: str, todo: list[str]) -> None:
    """A starter page for a step a teammate will build."""
    st.title(f"Step {step}: {title}")
    st.info(f"**Coming next.** Owner: {owner}", icon=":material/construction:")
    st.markdown(f"**Goal:** {goal}")
    st.markdown("**To build:**")
    st.markdown("\n".join(f"- {item}" for item in todo))
    if state.has_data():
        df = state.get_data()
        st.caption(f"Data from step 1 is available here: {len(df):,} rows × {df.shape[1]} columns.")
    else:
        st.caption("No data loaded yet. Load it in step 1 to use it here.")


def workflow_progress() -> None:
    """A checklist in the sidebar: which parts of the 8-step workflow are done."""
    steps = [
        ("Data loaded", state.has_data()),
        ("Problem defined", state.has_problem()),
        ("Features prepared", state.get_prepared() is not None),
        ("Models trained", bool(state.get_trained())),
        ("Model and cutoff chosen", state.get_chosen() is not None),
    ]
    done = sum(ok for _, ok in steps)
    with st.sidebar:
        st.markdown("**Progress**")
        st.progress(done / len(steps))
        st.markdown("  \n".join(
            f":green[:material/check_circle:] {label}" if ok else f":gray[:material/radio_button_unchecked:] :gray[{label}]"
            for label, ok in steps
        ))


# Risk colours used on step 8's result card (same green and amber as the charts; red for scams).
RISK_COLOURS = {"High risk": "#d92d20", "Medium risk": "#eda100", "Low risk": "#1baf7a"}


# Step 8's "Gen Z mode": a headline and a one-line tip per risk tier. The professional
# wording (tier name, trust score, probability) stays on the card underneath.
GENZ_POSTING = {
    "High risk": ("Sorry big dawg, you're getting scammed 💀",
                  "Major scam energy. Do not send money, your SSN or your bank info."),
    "Medium risk": ("Hmm, kinda sus 🤨",
                    "A few red flags. Look the company up yourself before you go any further."),
    "Low risk": ("You're good, bestie ✅",
                 "No cap, this one looks legit. Still check the company's real website before applying."),
}
GENZ_MESSAGE = {
    "High risk": ("Big red flag energy 🚩", "This message is giving scammer. Do not reply with personal info."),
    "Medium risk": ("Lowkey sus 👀", "Something's off. Verify who sent it before you answer."),
    "Low risk": ("Looks clean ✨", "No warning signs here. Still, never pay to get a job."),
}


def result_card(big: str, out_of: str, headline: str, detail: str, colour: str, fill: float) -> None:
    """A large, coloured result card: a big number, a headline, one line of detail and a bar.

    `fill` is how full the bar is, from 0 to 1. Kept on one line of HTML on purpose:
    Markdown treats indented HTML as a code block.
    """
    fill = max(0.0, min(1.0, fill))
    html = (
        f'<div style="border:1px solid {colour}66;border-left:6px solid {colour};background:{colour}17;'
        f'border-radius:12px;padding:18px 22px;margin:6px 0 10px">'
        f'<div style="display:flex;align-items:baseline;gap:20px;flex-wrap:wrap">'
        f'<div style="font-size:3.2rem;font-weight:700;line-height:1;color:{colour}">{big}'
        f'<span style="font-size:1.2rem;opacity:.7">{out_of}</span></div>'
        f'<div><div style="font-size:1.4rem;font-weight:650;color:{colour}">{headline}</div>'
        f'<div style="opacity:.75">{detail}</div></div></div>'
        f'<div style="margin-top:14px;height:10px;border-radius:5px;background:rgba(128,128,128,.22);overflow:hidden">'
        f'<div style="width:{fill * 100:.0f}%;height:100%;background:{colour}"></div></div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def next_step_button(page: str, label: str, key: str) -> None:
    """A primary button that takes the user to the next step."""
    if st.button(label, type="primary", icon=":material/arrow_forward:", key=key):
        st.switch_page(page)


def tagline(text: str, cat: str | None = None) -> None:
    """A short, witty subtitle under a step's title, with an optional cat beside it."""
    from src import cats  # local import: cats is optional decoration

    if cat and cats.path(cat).exists():
        words, pic = st.columns([5, 1], vertical_alignment="center")
        words.markdown(f"##### _{text}_")
        with pic:
            cats.show(cat, 130)
    else:
        st.markdown(f"##### _{text}_")


THEMES = ["System", "Light", "Dark"]

# Clicks Streamlit's own theme switch in the ⋮ menu (System / Light / Dark), with the
# menu hidden while it happens. No page reload, so loaded data and trained models stay.
_SWITCH_JS = """
<script>
(async () => {
  const doc = window.parent && window.parent.document && window.parent.document.querySelector('[data-testid="stMainMenu"]')
    ? window.parent.document : document;
  const hide = doc.createElement('style');
  hide.textContent = '[data-baseweb="popover"]{opacity:0 !important}';
  doc.head.appendChild(hide);
  const wait = ms => new Promise(r => setTimeout(r, ms));
  try {
    const menu = doc.querySelector('[data-testid="stMainMenu"] button') || doc.querySelector('[data-testid="stMainMenu"]');
    if (!menu) return;
    menu.click();
    let item = null;
    for (let i = 0; i < 20 && !item; i++) { await wait(50); item = doc.querySelector('[data-testid="stMainMenuItem-theme-__CHOICE__"]'); }
    if (item) item.click();
    await wait(100);
    if (doc.querySelector('[data-testid="stMainMenuList"]')) doc.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}));
  } finally {
    setTimeout(() => hide.remove(), 300);
  }
})();
</script>
"""


def _queue_theme() -> None:
    st.session_state["_theme_pending"] = st.session_state.get("theme_choice")


def theme_switcher() -> None:
    """System / Light / Dark switch at the bottom of the sidebar."""
    with st.sidebar:
        st.segmented_control(
            "Theme", THEMES, key="theme_choice", width="stretch",
            on_change=_queue_theme, label_visibility="collapsed",
        )
        choice = st.session_state.pop("_theme_pending", None)
        if choice in THEMES:
            st.html(_SWITCH_JS.replace("__CHOICE__", choice), unsafe_allow_javascript=True)
