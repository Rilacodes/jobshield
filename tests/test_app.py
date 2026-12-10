"""Smoke tests that run each page headlessly with Streamlit's AppTest."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted((ROOT / "app_pages").glob("*.py"))


def test_main_app_starts_without_errors():
    at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
    assert not at.exception
    assert at.title[0].value == "Step 1: Upload data"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_every_page_runs_without_data(page):
    # Open each page through app.py, the way a user reaches it from the sidebar.
    at = AppTest.from_file(str(ROOT / "app.py"))
    at.switch_page(f"app_pages/{page.name}").run(timeout=30)
    assert not at.exception


def test_upload_page_previews_loaded_data():
    df = pd.DataFrame(
        {
            "job_id": range(1, 11),
            "title": ["Data entry clerk"] * 10,
            "salary_range": [None] * 5 + ["40-50k"] * 5,
            "fraudulent": [0] * 9 + [1],
        }
    )
    at = AppTest.from_file(str(ROOT / "app_pages" / "1_upload.py"))
    at.session_state["data"] = df
    at.session_state["data_source"] = "test.csv"
    at.run(timeout=30)
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Rows"] == "10"
    assert metrics["Columns"] == "4"
    assert metrics["Missing cells"] == "5"
    # Flags the ID column and the class imbalance
    assert any("job_id" in i.value for i in at.info)
    assert any("accuracy will be misleading" in c.value for c in at.caption)


def test_placeholder_helper_still_works():
    """No step is a placeholder any more, but teammates can still use ui.placeholder for new pages."""
    script = (
        "import pandas as pd\n"
        "import streamlit as st\n"
        "from src import ui\n"
        "st.session_state['data'] = pd.DataFrame({'a': [1, 2, 3]})\n"
        "ui.placeholder(step=9, title='New step', owner='Anyone', goal='Try it', todo=['one'])\n"
    )
    at = AppTest.from_string(script).run(timeout=30)
    assert not at.exception
    assert at.title[0].value == "Step 9: New step"
    assert any("3 rows" in c.value for c in at.caption)


def _app_with_data(df):
    at = AppTest.from_file(str(ROOT / "app.py"))
    at.session_state["data"] = df
    at.session_state["data_source"] = "test.csv"
    return at


def test_step2_defaults_to_fraudulent_and_saves_choice():
    df = pd.DataFrame({"job_id": range(100), "fraudulent": [0] * 95 + [1] * 5})
    at = _app_with_data(df)
    at.switch_page("app_pages/2_define_problem.py").run(timeout=30)
    assert not at.exception
    assert at.selectbox[0].value == "fraudulent"
    assert at.session_state["target"] == "fraudulent"
    assert at.session_state["positive_class"] == 1
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Scam postings"] == "5"
    assert metrics["Its accuracy"] == "95.0%"
    assert metrics["Scams it catches (recall)"] == "0%"


def test_step2_explains_when_no_target_exists():
    at = _app_with_data(pd.DataFrame({"a": [1, 2, 3]}))
    at.switch_page("app_pages/2_define_problem.py").run(timeout=30)
    assert not at.exception
    assert "No column has exactly two values" in at.error[0].value


def test_step2_without_data_points_back_to_step1():
    at = AppTest.from_file(str(ROOT / "app.py"))
    at.switch_page("app_pages/2_define_problem.py").run(timeout=30)
    assert not at.exception
    assert "Load data in" in at.info[0].value


def test_loading_new_data_clears_old_target():
    at = _app_with_data(pd.DataFrame({"fraudulent": [0, 1]}))
    at.switch_page("app_pages/2_define_problem.py").run(timeout=30)
    assert at.session_state["target"] == "fraudulent"
    at.switch_page("app_pages/1_upload.py").run(timeout=30)
    clear = next(b for b in at.button if b.label == "Clear data and start over")
    clear.click().run(timeout=30)
    assert at.session_state["target"] is None


def test_step3_needs_a_target_first():
    at = _app_with_data(pd.DataFrame({"fraudulent": [0, 1]}))
    at.switch_page("app_pages/3_explore.py").run(timeout=30)
    assert not at.exception
    assert "Choose what to predict" in at.info[0].value


def test_step3_runs_on_emscad_like_data():
    from tests.test_explore import postings

    at = _app_with_data(postings())
    at.session_state["target"] = "fraudulent"
    at.session_state["positive_class"] = 1
    at.switch_page("app_pages/3_explore.py").run(timeout=60)
    assert not at.exception
    headers = [h.value for h in at.header]
    assert headers == ["Red flags 🚩", "Scam rate by category: which industries are sus",
                       "The words in the posting: reading between the lines"]


def test_step4_prepares_features():
    from tests.test_features import synthetic

    at = _app_with_data(synthetic())
    at.session_state["target"] = "fraudulent"
    at.session_state["positive_class"] = 1
    at.switch_page("app_pages/4_prepare.py").run(timeout=60)
    assert not at.exception
    assert at.session_state["prepared"] is None
    at.button[0].click().run(timeout=120)  # the form's "Prepare data" button
    assert not at.exception
    prepared = at.session_state["prepared"]
    assert prepared is not None
    metrics = {m.label: m.value for m in at.metric}
    assert int(metrics["Test postings"]) == len(prepared.y_test)


def test_changing_target_clears_prepared_features():
    from src import state  # noqa: F401  (imported for clarity: set_problem does the clearing)
    from tests.test_features import synthetic

    at = _app_with_data(synthetic())
    at.session_state["target"] = "fraudulent"
    at.session_state["positive_class"] = 1
    at.session_state["prepared"] = "stale"
    at.switch_page("app_pages/2_define_problem.py").run(timeout=30)
    assert at.session_state["prepared"] == "stale"  # same target: kept
    at.radio[0].set_value(0).run(timeout=30)        # now "0" means scam
    assert at.session_state["prepared"] is None


def _app_with_prepared():
    from src import features as F
    from tests.test_features import synthetic

    df = synthetic()
    at = _app_with_data(df)
    at.session_state["target"] = "fraudulent"
    at.session_state["positive_class"] = 1
    at.session_state["prepared"] = F.prepare(df, "fraudulent", 1, F.PrepOptions(tfidf_min_df=2))
    return at


def test_step5_needs_prepared_features():
    from tests.test_features import synthetic

    at = _app_with_data(synthetic())
    at.session_state["target"] = "fraudulent"
    at.session_state["positive_class"] = 1
    at.switch_page("app_pages/5_model.py").run(timeout=30)
    assert not at.exception
    assert "Prepare the features" in at.info[0].value


def test_step5_trains_the_chosen_model():
    at = _app_with_prepared()
    at.switch_page("app_pages/5_model.py").run(timeout=30)
    assert not at.exception
    at.multiselect[0].set_value(["LASSO logistic regression"])
    at.button[0].click().run(timeout=180)
    assert not at.exception
    trained = at.session_state["trained"]
    assert list(trained) == ["LASSO logistic regression"]
    assert any("highest cross-validated AUC" in m.value for m in at.markdown)


def test_new_features_clear_trained_models():
    at = _app_with_prepared()
    at.session_state["trained"] = {"old": object()}
    at.switch_page("app_pages/4_prepare.py").run(timeout=30)
    at.button[0].click().run(timeout=120)   # prepare again
    assert at.session_state["trained"] == {}


def _app_with_trained():
    from src import models as M

    at = _app_with_prepared()
    p = at.session_state["prepared"]
    at.session_state["trained"] = {"LASSO logistic regression": M.tune("LASSO logistic regression", p.X_train, p.y_train)}
    return at


def test_step6_needs_trained_models():
    at = _app_with_prepared()
    at.switch_page("app_pages/6_evaluate.py").run(timeout=30)
    assert not at.exception
    assert "Train at least one model" in at.info[0].value


def test_step6_evaluates_and_saves_the_choice():
    at = _app_with_trained()
    at.switch_page("app_pages/6_evaluate.py").run(timeout=120)
    assert not at.exception
    assert [h.value for h in at.header][:3] == [
        "1. How well each model ranks scams", "2. Choose a model and a cutoff: where do we draw the line?",
        "3. Results on the test postings: the report card 📝"]
    chosen = at.session_state["chosen"]
    assert chosen["model"] == "LASSO logistic regression"
    assert 0 < chosen["cutoff"] < 1
    assert chosen["cost_missed"] == 2000 and chosen["cost_false_alarm"] == 100
    metrics = {m.label for m in at.metric}
    assert {"Scams caught (recall)", "Flags that are scams (precision)", "Cost with this model"} <= metrics


def test_retraining_clears_the_choice():
    at = _app_with_trained()
    at.switch_page("app_pages/6_evaluate.py").run(timeout=120)
    assert at.session_state["chosen"] is not None
    at.switch_page("app_pages/5_model.py").run(timeout=30)
    at.multiselect[0].set_value(["LASSO logistic regression"])
    at.button[0].click().run(timeout=180)
    assert at.session_state["chosen"] is None


def test_step7_explains_the_model():
    at = _app_with_trained()
    at.switch_page("app_pages/7_interpret.py").run(timeout=180)
    assert not at.exception
    headers = [h.value for h in at.header]
    assert headers[:3] == ["1. What the model relies on (its secret sauce)",
                           "2. Red flags with a direction (LASSO lassos the important ones)",
                           "3. How stable are these red flags? Trust issues, tested"]
    run = next(b for b in at.button if b.label == "Run the bootstrap")
    at.select_slider[0].set_value(10)
    run.click().run(timeout=300)
    assert not at.exception
    assert any("kept in at least 90%" in m.value for m in at.markdown)


def _app_with_chosen():
    at = _app_with_trained()
    at.session_state["chosen"] = {"model": "LASSO logistic regression", "cutoff": 0.5,
                                  "cost_missed": 2000, "cost_false_alarm": 100}
    return at


def test_step8_needs_a_chosen_model():
    at = _app_with_trained()
    at.switch_page("app_pages/8_check_posting.py").run(timeout=60)
    assert not at.exception
    assert "Choose a model and a cutoff" in at.info[0].value


def test_step8_checks_the_suspicious_sample(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = _app_with_chosen()
    at.switch_page("app_pages/8_check_posting.py").run(timeout=60)
    assert not at.exception
    next(b for b in at.button if b.label == "Try a suspicious sample").click().run(timeout=60)
    next(b for b in at.button if b.label == "Check this posting").click().run(timeout=120)
    assert not at.exception
    card = next(m.value for m in at.markdown if "/100" in m.value)  # the coloured result card
    assert "Trust score" in card and "scam probability" in card
    assert any(tier in card for tier in ("High risk", "Medium risk", "Low risk"))
    assert [s.value for s in at.subheader][:3] == ["Why (the receipts 🧾)", "Warning signs from FTC and BBB guidance 🚩",
                                                  "Explanation, in plain English"]
    assert any("risk indicators, not a verdict" in m.value for m in at.markdown)


def test_step8_checks_a_message_without_a_model_score(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = _app_with_chosen()
    at.switch_page("app_pages/8_check_posting.py").run(timeout=60)
    at.radio[0].set_value("Recruiter message").run(timeout=60)
    next(b for b in at.button if b.label == "Try a sample message").click().run(timeout=60)
    next(b for b in at.button if b.label == "Check this message").click().run(timeout=60)
    assert not at.exception
    assert any("Messages get no model score" in i.value for i in at.info)
    assert not any(m.label == "Trust score" for m in at.metric)


def test_genz_wording_covers_every_risk_tier():
    from src import ui
    for table in (ui.GENZ_POSTING, ui.GENZ_MESSAGE):
        assert set(table) == set(ui.RISK_COLOURS)
        assert all(headline and tip for headline, tip in table.values())


def test_step8_ai_chat_answers_and_keeps_the_result(monkeypatch):
    from src import assistant as A

    calls = {"explain": 0, "chat": []}

    def fake_explain(facts, api_key, model=None, client=None):
        calls["explain"] += 1
        return "Fake AI explanation."

    def fake_chat(facts, explanation, history, api_key, model=None, client=None):
        calls["chat"].append(history[-1]["content"])
        return "Fake AI answer."

    monkeypatch.setattr(A, "explain", fake_explain)
    monkeypatch.setattr(A, "chat", fake_chat)
    at = _app_with_chosen()
    at.secrets["OPENAI_API_KEY"] = "sk-test"
    at.switch_page("app_pages/8_check_posting.py").run(timeout=60)
    next(b for b in at.button if b.label == "Try a suspicious sample").click().run(timeout=60)
    next(b for b in at.button if b.label == "Check this posting").click().run(timeout=120)
    assert not at.exception
    assert any("Fake AI explanation." in m.value for m in at.markdown)

    at.chat_input[0].set_value("What should I reply?").run(timeout=120)
    assert not at.exception
    assert calls["chat"] == ["What should I reply?"]
    assert any("Fake AI answer." in m.value for m in at.markdown)
    assert any("/100" in m.value for m in at.markdown)        # the result card is still there
    assert calls["explain"] == 1                               # the explanation isn't rewritten

    at.run(timeout=60)                                         # the conversation stays on a rerun
    assert any("What should I reply?" in m.value for m in at.markdown)
    assert any("Fake AI answer." in m.value for m in at.markdown)
