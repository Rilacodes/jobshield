"""The AI assistant: explains a check in calm, plain language.

Uses the OpenAI API when a key is configured (Streamlit secrets or the
OPENAI_API_KEY environment variable). Without a key, it writes a plain
explanation from the same facts, so the app still works. Pasted text is sent
only to OpenAI to generate the explanation; JobShield doesn't store it.
"""

from __future__ import annotations

import os

DEFAULT_MODEL = "gpt-4o-mini"  # change with OPENAI_MODEL in secrets if the class key uses another model

SYSTEM_PROMPT = """You are Mochico, JobShield's cat assistant. You help university career advisors and students judge \
whether a job posting or recruiter message may be a scam.

Rules:
- Be calm, kind and non-judgmental. Many people who receive scams are smart and careful.
- Explain the warning signs found, in plain language, using only the facts provided. Don't invent details.
- Never say a posting IS a scam or that a company is fraudulent. Say it shows risk indicators.
- If the risk is low, say so, but mention that no tool is perfect.
- End with 2-4 concrete next steps (for example: find the company's website yourself and contact them \
there; never pay for a job or equipment; don't share bank or ID details before a verified offer; \
report scams at ReportFraud.ftc.gov).
- Keep it under 180 words. No headings; short paragraphs or a short list are fine."""


def get_api_key(secrets=None) -> str | None:
    """The OpenAI key from Streamlit secrets or the environment, or None."""
    try:
        if secrets is not None and "OPENAI_API_KEY" in secrets:
            return str(secrets["OPENAI_API_KEY"]) or None
    except Exception:  # no secrets file at all
        pass
    return os.environ.get("OPENAI_API_KEY") or None


def get_model(secrets=None) -> str:
    try:
        if secrets is not None and "OPENAI_MODEL" in secrets:
            return str(secrets["OPENAI_MODEL"])
    except Exception:
        pass
    return os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)


def build_facts(kind: str, text: str, verdict=None, flags: list[dict] | None = None,
                similar: dict | None = None) -> str:
    """The facts the assistant may use, as plain text."""
    lines = [f"Type: {kind}"]
    if verdict is not None:
        lines.append(f"Model risk tier: {verdict.tier} (trust score {verdict.trust_score}/100; "
                     f"scam probability {verdict.probability:.0%}; flag cutoff {verdict.cutoff:.0%}).")
        if verdict.reasons_up:
            lines.append("Raised the risk: " + "; ".join(r["reason"] for r in verdict.reasons_up) + ".")
        if verdict.reasons_down:
            lines.append("Lowered the risk: " + "; ".join(r["reason"] for r in verdict.reasons_down) + ".")
    else:
        lines.append("No model score (the model was trained on full job postings, not short messages).")
    if flags:
        lines.append("Warning signs found: " + "; ".join(f"{f['warning sign']} ({f['found']})" for f in flags) + ".")
    else:
        lines.append("No rule-based warning signs found.")
    if similar and similar.get("scam"):
        s = similar["scam"][0]
        lines.append(f"Most similar known scam in the training data: \"{s['title']}\" (similarity {s['similarity']:.2f}).")
    lines.append(f"Text (may be truncated):\n{(text or '')[:3000]}")
    return "\n".join(lines)


def offline_explanation(kind: str, verdict=None, flags: list[dict] | None = None) -> str:
    """A plain explanation without the AI, from the same facts."""
    parts = []
    if verdict is not None:
        parts.append(f"JobShield rates this {kind.lower()} **{verdict.tier.lower()}** "
                     f"(trust score {verdict.trust_score}/100).")
        if verdict.reasons_up:
            parts.append("What raised the risk: " + "; ".join(r["reason"] for r in verdict.reasons_up) + ".")
        if verdict.reasons_down:
            parts.append("What lowered it: " + "; ".join(r["reason"] for r in verdict.reasons_down) + ".")
    if flags:
        parts.append(f"It shows {len(flags)} common warning sign{'s' if len(flags) != 1 else ''}: "
                     + "; ".join(f["warning sign"] for f in flags) + ".")
    elif verdict is None:
        parts.append("None of the common warning signs appear in this message.")
    parts.append("These are risk indicators, not a verdict. Before applying, find the company's website "
                 "yourself and contact them there, never pay for a job or equipment, and don't share bank "
                 "or ID details before a verified offer. Report scams at ReportFraud.ftc.gov.")
    return " ".join(parts)


def explain(facts: str, api_key: str, model: str = DEFAULT_MODEL, client=None) -> str:
    """Ask the AI to explain the facts. Raises on API errors (the page shows a fallback)."""
    if client is None:
        from openai import OpenAI  # imported here so the app runs without the package

        client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": facts}],
        temperature=0.3,
        max_tokens=400,
    )
    return response.choices[0].message.content.strip()


CHAT_PROMPT = """You are Mochico, JobShield's cat assistant, answering follow-up questions about ONE job posting or \
recruiter message that JobShield has already checked. The first message holds the facts JobShield found; \
your earlier explanation follows it.

Rules:
- Answer the question asked, in plain language, in under 120 words. Short paragraphs or a short list.
- Ground answers in the facts provided. For general job-search safety (how to verify a company, what to \
reply, how to report), give practical, widely accepted advice.
- Never say the posting IS a scam or that a company is fraudulent. Talk about risk indicators.
- If someone may already have shared money, bank details or ID, tell them calmly to contact their bank, \
watch their accounts, and report it at ReportFraud.ftc.gov (and IdentityTheft.gov for stolen identity).
- If a question has nothing to do with this posting or job scams, say so in one friendly line and offer \
to help with the posting instead.
- Be calm and kind. Never make the person feel foolish.
- If asked who you are: you're Mochico, the JobShield cat, named after Mochi (a cat) and Coco (a dog)."""

MAX_TURNS = 10  # past messages sent along with each question, to keep requests small


def chat(facts: str, explanation: str, history: list[dict], api_key: str, model: str = DEFAULT_MODEL,
         client=None) -> str:
    """Answer the latest question in `history` (a list of {"role", "content"}) about this posting.
    Raises on API errors (the page shows a friendly message instead)."""
    if client is None:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
    messages = [{"role": "system", "content": CHAT_PROMPT},
                {"role": "user", "content": facts},
                {"role": "assistant", "content": explanation}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-MAX_TURNS:]]
    response = client.chat.completions.create(model=model, messages=messages, temperature=0.3, max_tokens=300)
    return response.choices[0].message.content.strip()
