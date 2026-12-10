import numpy as np
import pandas as pd
import pytest

from src import assistant as A
from src import check as C
from src import features as F
from src import models as M
from tests.test_features import synthetic


@pytest.fixture(scope="module")
def setup():
    df = synthetic(n=300)
    p = F.prepare(df, "fraudulent", 1, F.PrepOptions(tfidf_min_df=2, min_category_count=5))
    lasso = M.lasso_logistic(1.0).fit(p.X_train, p.y_train)
    return df, p, lasso


def test_posting_frame_treats_blanks_as_missing():
    row = C.posting_frame({"title": "  Clerk ", "description": "", "has_company_logo": True}).iloc[0]
    assert row["title"] == "Clerk"
    assert row["description"] is None
    assert row["has_company_logo"] == 1 and row["telecommuting"] == 0
    assert list(C.posting_frame({}).columns) == C.POSTING_FIELDS


def test_red_flags_on_the_samples():
    sus = {f["warning sign"] for f in C.red_flags(C.all_text(C.SAMPLES["Suspicious: remote data entry"]))}
    assert {"Asks you to pay or buy equipment", "Moves the chat to WhatsApp, Telegram or text",
            "Hired without a real interview", "Data entry / reshipping / payment processing work"} <= sus
    assert C.red_flags(C.all_text(C.SAMPLES["Typical: software engineer"])) == []
    msg = {f["warning sign"] for f in C.red_flags(C.SAMPLE_MESSAGE)}
    assert {"Uses a free email address", "Pay sounds too good for the work"} <= msg


@pytest.mark.parametrize("text, sign", [
    ("Please send your social security number", "Asks for bank, SSN or ID details early"),
    ("We will mail you a check; deposit the check and send back the rest", "Mentions depositing a check or sending money"),
    ("Contact recruiter@yahoo.com", "Uses a free email address"),
    ("Earn $1,500 per week from home", "Pay sounds too good for the work"),
])
def test_individual_red_flags(text, sign):
    assert sign in {f["warning sign"] for f in C.red_flags(text)}


def test_red_flags_show_the_matching_text():
    f = C.red_flags("Hello, please message us on Telegram today.")[0]
    assert "Telegram" in f["found"]


def test_risk_tiers():
    assert C.risk_tier(0.30, 0.2) == "High risk"
    assert C.risk_tier(0.20, 0.2) == "High risk"
    assert C.risk_tier(0.12, 0.2) == "Medium risk"
    assert C.risk_tier(0.05, 0.2) == "Low risk"


def test_strength_labels():
    assert C.strength(1.5) == "Strong" and C.strength(-0.5) == "Moderate" and C.strength(0.1) == "Slight"


def test_check_posting_scores_and_explains(setup):
    df, p, lasso = setup
    scam_like = {"title": "Data Entry Clerk", "description": "Work from home! Earn cash weekly, no experience needed. URGENT!!",
                 "location": "US, TX, Houston", "telecommuting": 1, "has_company_logo": 0}
    real_like = {"title": "Nurse", "description": "Join our team to build products and support customers.",
                 "company_profile": "We are a real company with a long history.", "location": "US, KS, Lawrence",
                 "has_company_logo": 1, "requirements": "Reliable and organized"}
    v1 = C.check_posting(lasso, p, scam_like, cutoff=0.5)
    v2 = C.check_posting(lasso, p, real_like, cutoff=0.5)
    assert v1.probability > v2.probability
    assert v1.tier == "High risk" and v2.tier == "Low risk"
    assert v1.trust_score == round(100 * (1 - v1.probability))
    assert v1.reasons_up, "a scam-like posting should have reasons that raised its risk"
    assert all(r["change"] > 0 for r in v1.reasons_up) and all(r["change"] < 0 for r in v1.reasons_down)


def test_similar_known_finds_the_template(setup):
    df, p, _ = setup
    sim = C.similar_known(p, df, "Work from home! Earn cash weekly, no experience needed.")
    assert sim["scam"][0]["title"] == "Data Entry Clerk"
    assert sim["scam"][0]["similarity"] > sim["real"][0]["similarity"]


def test_facts_and_offline_explanation(setup):
    df, p, lasso = setup
    v = C.check_posting(lasso, p, {"title": "Data Entry Clerk", "description": "Earn cash from home"}, 0.5)
    flags = C.red_flags("data entry, message us on WhatsApp")
    facts = A.build_facts("Job posting", "Data Entry Clerk", v, flags, None)
    assert "Model risk tier" in facts and "WhatsApp" in facts
    text = A.offline_explanation("Job posting", v, flags)
    assert "risk indicators, not a verdict" in text and "ReportFraud.ftc.gov" in text
    assert "WhatsApp" in text   # names keep their capital letters
    msg = A.offline_explanation("Recruiter message", None, [])
    assert "None of the common warning signs" in msg


def test_explain_uses_the_client_and_the_rules():
    sent = {}

    class Fake:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    sent.update(kw)
                    msg = type("M", (), {"content": "  Calm explanation.  "})
                    return type("R", (), {"choices": [type("C", (), {"message": msg})]})

    out = A.explain("facts here", api_key="test", model="some-model", client=Fake)
    assert out == "Calm explanation."
    assert sent["model"] == "some-model"
    assert sent["messages"][0]["role"] == "system" and "Never say a posting IS a scam" in sent["messages"][0]["content"]
    assert sent["messages"][1]["content"] == "facts here"


def test_api_key_lookup(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert A.get_api_key({}) is None
    assert A.get_api_key({"OPENAI_API_KEY": "sk-from-secrets"}) == "sk-from-secrets"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    assert A.get_api_key(None) == "sk-from-env"
    assert A.get_model({"OPENAI_MODEL": "other"}) == "other"


def test_chat_sends_the_facts_the_explanation_and_the_question():
    sent = {}

    class Fake:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    sent.update(kw)
                    msg = type("M", (), {"content": " Reply politely, then verify. "})
                    return type("R", (), {"choices": [type("C", (), {"message": msg})]})

    history = [{"role": "user", "content": f"q{i}"} for i in range(30)]
    out = A.chat("facts here", "earlier explanation", history, api_key="test", model="m", client=Fake)
    assert out == "Reply politely, then verify."
    roles = [m["role"] for m in sent["messages"][:3]]
    assert roles == ["system", "user", "assistant"]
    assert "Never say the posting IS a scam" in sent["messages"][0]["content"]
    assert sent["messages"][1]["content"] == "facts here"
    assert sent["messages"][2]["content"] == "earlier explanation"
    assert sent["messages"][-1]["content"] == "q29"            # the latest question goes last
    assert len(sent["messages"]) == 3 + A.MAX_TURNS            # old turns are trimmed
