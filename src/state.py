"""How the steps share data.

Every step reads and writes through these helpers instead of touching
st.session_state directly, so the keys live in one place. Add new keys here
(for example, the fitted model in step 5) rather than inventing them in a page.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import cats

# Keys in st.session_state
DATA = "data"                # the working DataFrame (raw, as loaded in step 1)
DATA_SOURCE = "data_source"  # short label: file name or "EMSCAD sample"
TARGET = "target"            # name of the target column, set in step 2
POSITIVE = "positive_class"  # the target value that means "scam", set in step 2
PREPARED = "prepared"        # src.features.Prepared: split + fitted features, set in step 4
TRAINED = "trained"          # {model name: src.models.Trained}, set in step 5
OOF = "out_of_fold"          # {model name: out-of-fold training probabilities}, cached by step 6
CHOSEN = "chosen"            # {"model": name, "cutoff": float, "cost_missed": ..., "cost_false_alarm": ...}, step 6


def init() -> None:
    """Create every shared key once per session."""
    st.session_state.setdefault(DATA, None)
    st.session_state.setdefault(DATA_SOURCE, None)
    st.session_state.setdefault(TARGET, None)
    st.session_state.setdefault(POSITIVE, None)
    st.session_state.setdefault(PREPARED, None)
    st.session_state.setdefault(TRAINED, {})
    st.session_state.setdefault(OOF, {})
    st.session_state.setdefault(CHOSEN, None)


def set_problem(target: str, positive) -> None:
    if (target, positive) != (st.session_state.get(TARGET), st.session_state.get(POSITIVE)):
        st.session_state[PREPARED] = None  # features were built for a different target
        _reset_trained()
    st.session_state[TARGET] = target
    st.session_state[POSITIVE] = positive


def get_target() -> str | None:
    return st.session_state.get(TARGET)


def get_positive():
    return st.session_state.get(POSITIVE)


def has_problem() -> bool:
    return get_target() is not None


def set_data(df: pd.DataFrame, source: str) -> None:
    st.session_state[DATA] = df
    st.session_state[DATA_SOURCE] = source
    # New data means the old target choice and features may not apply any more.
    st.session_state[TARGET] = None
    st.session_state[POSITIVE] = None
    st.session_state[PREPARED] = None
    _reset_trained()


def get_data() -> pd.DataFrame | None:
    return st.session_state.get(DATA)


def get_source() -> str | None:
    return st.session_state.get(DATA_SOURCE)


def has_data() -> bool:
    return get_data() is not None


def clear_data() -> None:
    st.session_state[DATA] = None
    st.session_state[DATA_SOURCE] = None
    st.session_state[TARGET] = None
    st.session_state[POSITIVE] = None
    st.session_state[PREPARED] = None
    _reset_trained()


def set_prepared(prepared) -> None:
    st.session_state[PREPARED] = prepared
    _reset_trained()  # models trained on old features no longer apply


def _reset_trained() -> None:
    st.session_state[TRAINED] = {}
    st.session_state[OOF] = {}
    st.session_state[CHOSEN] = None


def set_trained(trained: dict) -> None:
    st.session_state[TRAINED] = trained
    st.session_state[OOF] = {}      # models changed, so cached predictions and the choice are stale
    st.session_state[CHOSEN] = None


def get_oof(name: str):
    return (st.session_state.get(OOF) or {}).get(name)


def set_oof(name: str, probabilities) -> None:
    st.session_state.setdefault(OOF, {})
    st.session_state[OOF] = {**st.session_state[OOF], name: probabilities}


def set_chosen(model: str, cutoff: float, cost_missed: float, cost_false_alarm: float) -> None:
    st.session_state[CHOSEN] = {"model": model, "cutoff": float(cutoff),
                                "cost_missed": float(cost_missed), "cost_false_alarm": float(cost_false_alarm)}


def get_chosen():
    return st.session_state.get(CHOSEN)


def get_trained() -> dict:
    return st.session_state.get(TRAINED) or {}


def require_trained() -> dict:
    """Use at the top of steps 6-8: needs at least one model from step 5."""
    require_prepared()
    trained = get_trained()
    if not trained:
        cats.blocked("No models, no magic. Train at least one model in **Step 5: Model & tune** first.", "company_future")
        st.page_link("app_pages/5_model.py", label="Go to Step 5: Model & tune", icon=":material/model_training:")
        st.stop()
    return trained


def get_prepared():
    return st.session_state.get(PREPARED)


def require_prepared():
    """Use at the top of steps 5-8: needs the features from step 4."""
    require_problem()
    prepared = get_prepared()
    if prepared is None:
        cats.blocked("The models are hungry. Prepare the features in **Step 4: Prepare** first.", "floor")
        st.page_link("app_pages/4_prepare.py", label="Go to Step 4: Prepare", icon=":material/tune:")
        st.stop()
    return prepared


def require_problem() -> tuple[pd.DataFrame, str, object]:
    """Use at the top of steps 3-8: needs data (step 1) and a target (step 2).

    Returns (data, target column, value that means scam).
    """
    df = require_data()
    target = get_target()
    if target is None or target not in df.columns:
        cats.blocked("Can't solve a mystery without a question. Choose what to predict in **Step 2: Define problem** first.", "sleepy")
        st.page_link("app_pages/2_define_problem.py", label="Go to Step 2: Define problem", icon=":material/flag:")
        st.stop()
    return df, target, get_positive()


def require_data() -> pd.DataFrame:
    """Use at the top of steps 2-8: stops the page with a hint if step 1 is not done."""
    df = get_data()
    if df is None:
        cats.blocked("Nothing to see here (literally). Load data in **Step 1: Upload** first.", "missing")
        st.page_link("app_pages/1_upload.py", label="Go to Step 1: Upload", icon=":material/upload:")
        st.stop()
    return df
