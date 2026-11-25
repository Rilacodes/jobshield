"""Checking one posting or recruiter message: score, reasons, red flags, similar scams.

Everything here is a risk indicator, never a verdict. No Streamlit here, so it
can be unit-tested; the AI explanation lives in src/assistant.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from src.features import Prepared
from src.interpret import feature_groups

POSTING_FIELDS = ["title", "location", "company_profile", "description", "requirements", "benefits",
                  "salary_range", "employment_type", "required_experience", "required_education",
                  "function", "industry", "telecommuting", "has_company_logo", "has_questions"]

# Warning signs from FTC and BBB job-scam guidance. Each: label -> (regex on lower-case text, why it matters)
RED_FLAG_RULES = {
    "Asks you to pay or buy equipment": (
        r"\b(?:pay|purchase|buy)\b[^.]{0,40}\b(?:equipment|laptop|software|training|kit|starter|fee|deposit)\b"
        r"|\b(?:registration|processing|application|training) fee\b",
        "Real employers don't make you pay to get a job or buy your own work equipment up front."),
    "Moves the chat to WhatsApp, Telegram or text": (
        r"\bwhats\s?app\b|\btelegram\b|\bsignal app\b|\bgoogle hangouts?\b|\btext (?:me|us) at\b",
        "Scammers move off job sites to avoid the site's fraud checks."),
    "Asks for bank, SSN or ID details early": (
        r"\bsocial security\b|\bssn\b|\bbank (?:account|details|info)|\brouting number\b|\bdriver'?s licen[cs]e\b"
        r"|\bcopy of (?:your )?id\b",
        "Bank and ID details belong in onboarding paperwork after a real offer, not in a first contact."),
    "Mentions depositing a check or sending money": (
        r"\bdeposit (?:a |the )?check\b|\bcheck deposit\b|\bmoney order\b|\bgift cards?\b|\bwire (?:the )?(?:money|funds)\b"
        r"|\bsend (?:back|the remaining)\b",
        "Fake-check scams: you deposit a check, send part of it back, and the check bounces later."),
    "Pay sounds too good for the work": (
        r"\$\s?\d{2,3}(?:\.\d+)?\s?(?:/|per\s)(?:hour|hr)\b.{0,80}\bno experience\b"
        r"|\bno experience\b.{0,80}\$\s?\d{2,3}(?:\.\d+)?\s?(?:/|per\s)(?:hour|hr)\b"
        r"|\$\s?(?:\d{1,3}(?:,\d{3})+|\d{3,})(?:\.\d+)?\s?(?:/|per\s|a\s)(?:week|day)\b",
        "High pay for simple tasks with no experience needed is a classic lure."),
    "Hired without a real interview": (
        r"\binterview (?:via|by|over|through) (?:chat|text|whatsapp|telegram|e-?mail)\b|\bno interview\b"
        r"|\byou(?:'ve| have) been (?:selected|hired)\b|\byour resume (?:was|has been) selected\b",
        "Real employers talk to you (phone or video) before hiring."),
    "Uses a free email address": (
        r"@(?:gmail|yahoo|outlook|hotmail|aol|proton(?:mail)?)\.com\b",
        "Recruiters at real companies usually write from the company's own domain."),
    "Pressure to act fast": (
        r"\burgent(?:ly)?\b|\bimmediately\b|\basap\b|\blimited (?:spots|positions|time)\b|\bact (?:now|fast)\b|\btoday only\b",
        "Pressure keeps you from checking the offer. (In EMSCAD this alone wasn't a strong scam signal.)"),
    "Data entry / reshipping / payment processing work": (
        r"\bdata entry\b|\breship(?:ping)?\b|\bpackage (?:forwarding|inspector)\b|\bpayment processing\b"
        r"|\bfinancial (?:assistant|agent) from home\b",
        "Common scam job types. In EMSCAD, 39.5% of postings mentioning data entry were scams."),
}

SAMPLES = {
    "Suspicious: remote data entry": {
        "title": "Remote Data Entry Clerk - Immediate Start",
        "location": "US, TX, Houston",
        "company_profile": "",
        "description": "Work from home! Earn $35/hr doing simple data entry. No experience needed. "
                       "We will send you a check to buy your equipment from our approved vendor. "
                       "Interview via chat on Telegram. Apply now, limited spots!",
        "requirements": "Must have a computer and internet.",
        "benefits": "Weekly pay. Flexible hours.",
        "salary_range": "60000-90000", "employment_type": "Part-time", "required_experience": "",
        "required_education": "", "function": "Administrative", "industry": "",
        "telecommuting": 1, "has_company_logo": 0, "has_questions": 0,
    },
    "Typical: software engineer": {
        "title": "Software Engineer, Payments Platform",
        "location": "US, KS, Lawrence",
        "company_profile": "We build accounting software used by 4,000 small businesses across the Midwest. "
                           "Founded in 2009, we have 180 employees in Lawrence and Kansas City.",
        "description": "Join the payments team to design and maintain services that process invoices. "
                       "You will work with product managers and designers, review code, and mentor interns.",
        "requirements": "3+ years of Python or Go. Experience with SQL databases and REST APIs. "
                        "Bachelor's degree in computer science or equivalent experience.",
        "benefits": "Health, dental and vision insurance, 401(k) match, 20 days PTO.",
        "salary_range": "", "employment_type": "Full-time", "required_experience": "Mid-Senior level",
        "required_education": "Bachelor's Degree", "function": "Engineering", "industry": "Computer Software",
        "telecommuting": 0, "has_company_logo": 1, "has_questions": 1,
    },
}

SAMPLE_MESSAGE = ("Hi! Your resume was selected for a remote assistant role, $45/hr, no experience needed. "
                  "Please reply on WhatsApp at +1 555 0100 to start today. We'll send a check for your "
                  "home-office equipment. - Jessica, HR (hiring.team.jobs@gmail.com)")


def posting_frame(fields: dict) -> pd.DataFrame:
    """One posting as a one-row table with the columns the model expects. Blank text counts as missing."""
    row = {}
    for f in POSTING_FIELDS:
        v = fields.get(f)
        if isinstance(v, str):
            v = v.strip() or None
        row[f] = v
    for f in ["telecommuting", "has_company_logo", "has_questions"]:
        row[f] = int(bool(row.get(f)))
    return pd.DataFrame([row])


def red_flags(text: str) -> list[dict]:
    """Which warning signs appear in the text, with the matching snippet and why it matters."""
    low = (text or "").lower()
    found = []
    for label, (pattern, why) in RED_FLAG_RULES.items():
        m = re.search(pattern, low, flags=re.DOTALL)
        if m:
            snippet = (text or "")[max(m.start() - 20, 0): m.end() + 20].strip()
            found.append({"warning sign": label, "found": f"…{snippet}…", "why it matters": why})
    return found


def all_text(fields: dict) -> str:
    return " ".join(str(fields.get(f) or "") for f in
                    ["title", "company_profile", "description", "requirements", "benefits"])


@dataclass
class Verdict:
    probability: float         # model's scam probability
    trust_score: int           # 0-100, higher = more trustworthy
    tier: str                  # "High risk" / "Medium risk" / "Low risk"
    cutoff: float
    reasons_up: list[dict] = field(default_factory=list)    # pushed toward scam
    reasons_down: list[dict] = field(default_factory=list)  # pushed toward real


def risk_tier(p: float, cutoff: float) -> str:
    """High at or above the step 6 cutoff (JobShield would flag it); Medium from half the cutoff."""
    if p >= cutoff:
        return "High risk"
    if p >= cutoff / 2:
        return "Medium risk"
    return "Low risk"


def _describe(group_label: str, fields: dict) -> str:
    """Plain-language description of a piece of information, using this posting's own value."""
    g = group_label
    simple = {
        "has company logo": "Has a company logo" if fields.get("has_company_logo") else "No company logo",
        "has screening questions": ("Has screening questions" if fields.get("has_questions")
                                    else "No screening questions"),
        "remote work offered": "Remote work offered" if fields.get("telecommuting") else "Not remote",
        "no company profile": "No company profile" if not fields.get("company_profile") else "Has a company profile",
        "no requirements listed": "No requirements listed" if not fields.get("requirements") else "Lists requirements",
        "no benefits listed": "No benefits listed" if not fields.get("benefits") else "Lists benefits",
        "no employment type": "No employment type" if not fields.get("employment_type") else "Gives an employment type",
        "salary listed": "Salary listed" if fields.get("salary_range") else "No salary listed",
        "all words (TF-IDF)": "The wording of the posting",
        "text length (log words)": f"Length: {len(all_text(fields).split())} words",
        "pressure words per 100 words": "Use of pressure words (urgent, immediately, guaranteed...)",
        "exclamation marks per 100 words": "Exclamation marks",
        "share of capital letters": "Share of capital letters",
    }
    if g in simple:
        return simple[g]
    if g.startswith("phrase: "):
        return f'Mentions "{g[len("phrase: "):]}"'
    col = g.replace(" ", "_")
    if col in fields or g in ("country",):
        value = fields.get(col) or (str(fields.get("location") or "").split(",")[0].strip() if g == "country" else "")
        return f"{g.capitalize()}: {value or '(not given)'}"
    return g


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def strength(change: float) -> str:
    """Plain-language size of a change in log-odds."""
    a = abs(change)
    return "Strong" if a >= 1.0 else "Moderate" if a >= 0.3 else "Slight"


def explain_one(model, prepared: Prepared, x: sparse.csr_matrix, fields: dict, top: int = 3) -> tuple[list, list]:
    """Which pieces of information moved THIS posting's score, and which way.

    For each piece (a red flag, a category column, or all the words) we replace
    the posting's value with a neutral one (the training average for a scaled
    signal, nothing for categories and words) and see how the scam log-odds
    change. Log-odds, not probability, so a very confident score (99.9%) still
    shows its reasons. Works for any model.
    """
    x = sparse.csr_matrix(x)
    base = _logit(float(model.predict_proba(x)[0, 1]))
    rows = []
    for g in feature_groups(prepared):
        x2 = x.tolil(copy=True)
        x2[0, g.start:g.end] = 0          # scaled signals: 0 = training average; dummies/words: absent
        change = base - _logit(float(model.predict_proba(sparse.csr_matrix(x2))[0, 1]))
        if abs(change) >= 0.1:            # > 0: this information raised the scam risk
            rows.append({"reason": _describe(g.label, fields), "change": change, "strength": strength(change)})
    rows.sort(key=lambda r: abs(r["change"]), reverse=True)
    up = [r for r in rows if r["change"] > 0][:top]
    down = [r for r in rows if r["change"] < 0][:top]
    return up, down


def check_posting(model, prepared: Prepared, fields: dict, cutoff: float) -> Verdict:
    x = prepared.transform_new(posting_frame(fields))
    p = float(model.predict_proba(x)[0, 1])
    up, down = explain_one(model, prepared, x, fields)
    return Verdict(probability=p, trust_score=int(round(100 * (1 - p))), tier=risk_tier(p, cutoff),
                   cutoff=cutoff, reasons_up=up, reasons_down=down)


def similar_known(prepared: Prepared, df: pd.DataFrame, text: str, top: int = 1) -> dict[str, list[dict]]:
    """Most similar TRAINING postings by wording (TF-IDF cosine), split into scams and real ones."""
    if "words" not in prepared.preprocessor.named_transformers_:
        return {"scam": [], "real": []}
    tfidf = prepared.preprocessor.named_transformers_["words"].named_steps["tfidf"]
    words = [i for i, n in enumerate(prepared.feature_names) if n.startswith("word: ")]
    if not words:
        return {"scam": [], "real": []}
    train_words = prepared.X_train[:, words[0]: words[-1] + 1]
    q = tfidf.transform([text or ""])
    sims = cosine_similarity(q, train_words).ravel()
    out = {}
    for label, cls in [("scam", 1), ("real", 0)]:
        idx = np.flatnonzero(prepared.y_train == cls)
        best = idx[np.argsort(sims[idx])[::-1][:top]]
        out[label] = [{"title": str(df.loc[prepared.train_index[i]].get("title", "")),
                       "similarity": float(sims[i])} for i in best]
    return out
