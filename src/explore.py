"""Exploratory analysis: which posting traits go with scams.

No Streamlit here, so every function can be unit-tested. Every function takes
the target column and the value that means "scam" from step 2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Red flags we can compute from EMSCAD-style columns. Each entry:
# label -> (column it needs, function giving True where the flag is present)
RED_FLAGS = {
    "No company logo": ("has_company_logo", lambda s: s == 0),
    "No company profile": ("company_profile", lambda s: s.isna() | (s.astype(str).str.strip() == "")),
    "No screening questions": ("has_questions", lambda s: s == 0),
    "Remote work offered": ("telecommuting", lambda s: s == 1),
    "Salary listed": ("salary_range", lambda s: s.notna()),
    "No requirements listed": ("requirements", lambda s: s.isna()),
    "No benefits listed": ("benefits", lambda s: s.isna()),
    "No employment type": ("employment_type", lambda s: s.isna()),
}

# Phrases often linked to job scams (from FTC and BBB scam guidance), as regular
# expressions on lower-cased text. EMSCAD masks contact details as #EMAIL_...#,
# #PHONE_...# and #URL_...#, so those placeholders mark where the original
# posting contained an email address, phone number or link.
SCAM_PHRASES = {
    "data entry": r"data entry",
    "work from home": r"work (?:from|at) home|home[- ]based",
    "no experience needed": r"no (?:prior )?experience (?:is )?(?:needed|necessary|required)",
    "earn / make money": r"\bearn\b|make money|extra income",
    "administrative assistant": r"admin(?:istrative)? assistant",
    "payroll / bookkeeping": r"payroll|accounting clerk|bookkeep",
    "immediate start": r"immediate(?:ly)? (?:start|hire|opening)|start immediately|\basap\b",
    "cash / sign-on bonus": r"\bcash\b|sign[- ]on bonus",
    "weekly or daily pay": r"weekly pay|paid weekly|daily pay|per week",
    "email address in text": r"#email_",
    "phone number in text": r"#phone_",
    "dollar amounts": r"\$\s?\d",
    "flexible hours": r"flexible (?:hours|schedule)",
    "apply now / urgent": r"apply now|urgent(?:ly)?",
}
PHRASE_TEXT_COLUMNS = ["title", "description", "requirements", "benefits"]


def is_scam(df: pd.DataFrame, target: str, positive) -> pd.Series:
    return df[target] == positive


def labeled(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rows with a known label; unlabeled rows can't say anything about scam rates."""
    return df[df[target].notna()]


def overall_rate(df: pd.DataFrame, target: str, positive) -> float:
    d = labeled(df, target)
    return float(is_scam(d, target, positive).mean()) if len(d) else 0.0


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add columns that are easier to explore than the raw ones (country from location)."""
    out = df.copy()
    if "location" in out.columns and "country" not in out.columns:
        country = out["location"].astype("string").str.split(",").str[0].str.strip()
        # Missing as np.nan (not None) so the imputer in step 4 fills it with "(not given)".
        out["country"] = country.astype(object).where(country.notna() & (country != ""), np.nan)
    return out


def red_flag_table(df: pd.DataFrame, target: str, positive, min_count: int = 20) -> pd.DataFrame:
    """Scam rate with and without each red flag that this dataset supports.

    'times as likely' compares the scam rate when the flag is present with the
    overall scam rate. Flags found on fewer than `min_count` postings are left
    out, since a rate from a handful of postings is mostly noise. Sorted from
    strongest to weakest flag.
    """
    d = labeled(df, target)
    scam = is_scam(d, target, positive)
    base = scam.mean() if len(d) else 0.0
    rows = []
    for label, (col, rule) in RED_FLAGS.items():
        if col not in d.columns:
            continue
        present = rule(d[col]).fillna(False).astype(bool)
        n_with = int(present.sum())
        if n_with < min_count or n_with == len(d):
            continue
        rate_with = float(scam[present].mean())
        rate_without = float(scam[~present].mean())
        rows.append(
            {
                "red flag": label,
                "postings with flag": n_with,
                "scam rate with flag": rate_with,
                "scam rate without flag": rate_without,
                "times as likely": (rate_with / base) if base else 0.0,
            }
        )
    table = pd.DataFrame(rows, columns=[
        "red flag", "postings with flag", "scam rate with flag", "scam rate without flag", "times as likely",
    ])
    return table.sort_values("scam rate with flag", ascending=False).reset_index(drop=True)


def category_columns(df: pd.DataFrame, target: str, max_levels: int = 200) -> list[str]:
    """Text columns with a manageable number of categories (not free text, not IDs)."""
    preferred = ["industry", "function", "employment_type", "required_experience",
                 "required_education", "country"]
    found = []
    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        if s.dtype == object or str(s.dtype) in ("string", "str", "category"):
            n = s.nunique(dropna=True)
            if 2 <= n <= max_levels:
                found.append(col)
    return [c for c in preferred if c in found] + [c for c in found if c not in preferred]


def rate_by_category(
    df: pd.DataFrame, col: str, target: str, positive, min_count: int = 50, top: int = 12
) -> pd.DataFrame:
    """Scam rate for each category with at least `min_count` postings, highest first.

    Small groups are left out because a rate from a handful of postings is mostly noise.
    """
    d = labeled(df, target)
    groups = d[col].astype("string").fillna("(not given)")
    scam = is_scam(d, target, positive)
    g = (
        pd.DataFrame({"category": groups, "scam": scam})
        .groupby("category", observed=True)["scam"]
        .agg(postings="size", scams="sum", **{"scam rate": "mean"})
        .reset_index()
    )
    g = g[g["postings"] >= min_count]
    g["scams"] = g["scams"].astype(int)
    return g.sort_values("scam rate", ascending=False).head(top).reset_index(drop=True)


def phrase_table(df: pd.DataFrame, target: str, positive, phrases: dict[str, str] | None = None,
                 min_count: int = 20) -> pd.DataFrame:
    """For each scam phrase: how many postings use it, the share of scam and real
    postings that contain it, and the scam rate among postings that contain it.

    Searches the posting's own text (title, description, requirements, benefits),
    not the company profile, which repeats across a company's postings.
    """
    d = labeled(df, target)
    cols = [c for c in PHRASE_TEXT_COLUMNS if c in d.columns]
    columns = ["phrase", "postings with phrase", "in scam postings", "in real postings", "scam rate"]
    if not cols or d.empty:
        return pd.DataFrame(columns=columns)
    text = pd.Series("", index=d.index, dtype=object)
    for c in cols:  # join one column at a time; much faster than row by row
        text = text + " " + d[c].fillna("").astype(str)
    text = text.str.lower()
    scam = is_scam(d, target, positive)
    rows = []
    for label, pattern in (phrases or SCAM_PHRASES).items():
        has = text.str.contains(pattern, regex=True)
        n = int(has.sum())
        if n < min_count:
            continue
        rows.append({
            "phrase": label,
            "postings with phrase": n,
            "in scam postings": float(has[scam].mean()) if scam.any() else 0.0,
            "in real postings": float(has[~scam].mean()) if (~scam).any() else 0.0,
            "scam rate": float(scam[has].mean()),
        })
    table = pd.DataFrame(rows, columns=columns)
    return table.sort_values("scam rate", ascending=False).reset_index(drop=True)


def text_length_by_class(df: pd.DataFrame, col: str, target: str, positive) -> dict[str, float]:
    """Median word count of a text column for scam and real postings (missing text counts as 0)."""
    d = labeled(df, target)
    words = d[col].fillna("").astype(str).str.split().str.len()
    scam = is_scam(d, target, positive)
    return {"scam": float(words[scam].median()), "real": float(words[~scam].median())}
