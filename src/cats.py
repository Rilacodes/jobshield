"""The JobShield cat: small helpers to show it while you wait and when a step is blocked.

Every helper checks the image exists first, so the app still works if assets/ is missing.
No Streamlit state here, so src/state.py and the pages can both use it.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def path(name: str) -> Path:
    return ASSETS / f"{name}.png"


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
    if path(name).exists():
        slot.image(str(path(name)), width=width)
    try:
        with st.spinner(text):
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
