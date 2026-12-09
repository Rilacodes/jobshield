"""The JobShield cat: small helpers to show it while you wait and when a step is blocked.

Every helper checks the image exists first, so the app still works if assets/ is missing.
No Streamlit state here, so src/state.py and the pages can both use it.
"""

from __future__ import annotations

import base64
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def path(name: str) -> Path:
    return ASSETS / f"{name}.png"


@lru_cache(maxsize=None)
def _data_uri(name: str) -> str:
    return "data:image/png;base64," + base64.b64encode(path(name).read_bytes()).decode()


def centered_html(names: list[str], width: int = 160) -> str:
    """HTML for one or more cats side by side, centered on the page."""
    imgs = "".join(
        f'<img src="{_data_uri(n)}" width="{width}" style="border-radius:8px;margin:0 6px">'
        for n in names if path(n).exists()
    )
    return f'<div style="text-align:center;margin:8px 0">{imgs}</div>' if imgs else ""


def show_centered(*names: str, width: int = 160) -> None:
    """One or more cats, centered on the page."""
    html = centered_html(list(names), width)
    if html:
        st.markdown(html, unsafe_allow_html=True)


def show(name: str, width: int = 180) -> None:
    """Show one cat picture, if it's in assets/."""
    if path(name).exists():
        st.image(str(path(name)), width=width)


@contextmanager
def waiting(text: str, name: str, width: int = 150):
    """A cat and a spinner while slow work runs; the cat disappears when it's done.

    The cat lives in its own slot, and the slot is cleared only after we have left it
    (clearing a slot from inside itself blanks the page). Don't write to the page inside
    the block: compute inside, show results after.
    """
    slot = st.empty()
    html = centered_html([name], width)
    if html:
        slot.markdown(html, unsafe_allow_html=True)
    try:
        with st.spinner(text):  # centered by the CSS in center_spinners()
            yield
    finally:
        slot.empty()


def first_time(key: str, text: str, name: str):
    """Like waiting(), but only the first time this key is computed in a session.

    For cached work: the first run is slow and gets a cat; later reruns return instantly,
    so no cat flashes on and off.
    """
    seen = st.session_state.setdefault("_cats_seen", set())
    if key in seen:
        return nullcontext()
    seen.add(key)
    return waiting(text, name)


def blocked(message: str, name: str) -> None:
    """A cat next to a 'do this step first' hint."""
    pic, msg = st.columns([1, 4], vertical_alignment="center")
    with pic:
        show(name, 150)
    with msg:
        st.info(message)


def center_spinners() -> None:
    """Center every spinner's icon and text, so they sit under the centered cats."""
    st.markdown(
        "<style>[data-testid='stElementContainer']:has(> [data-testid='stSpinner'])"
        " { align-self: center; }</style>",
        unsafe_allow_html=True,
    )
