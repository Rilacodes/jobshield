import pandas as pd

from src import charts, explore


def postings():
    # 10 postings, 2 scams. Both scams lack a logo; 1 real posting lacks one too.
    return pd.DataFrame(
        {
            "job_id": range(10),
            "location": ["US, KS, Lawrence"] * 6 + ["AU, NSW, Sydney"] * 3 + [None],
            "has_company_logo": [0, 0, 0] + [1] * 7,
            "telecommuting": [1, 0] + [0] * 8,
            "salary_range": [None] * 10,
            "industry": ["Oil & Energy"] * 4 + ["Education"] * 6,
            "title": ["Data Entry Clerk", "Admin", "Analyst"] + ["Teacher"] * 7,
            "description": ["Work from home, data entry, earn cash", "Earn weekly pay"]
            + ["Teach English to students"] * 8,
            "fraudulent": [1, 1] + [0] * 8,
        }
    )


def test_overall_rate():
    assert explore.overall_rate(postings(), "fraudulent", 1) == 0.2


def test_country_derived_from_location():
    df = explore.add_derived(postings())
    assert df["country"].tolist()[:7] == ["US"] * 6 + ["AU"]
    assert pd.isna(df["country"].iloc[-1])


def test_red_flags_compute_rates_and_lift():
    t = explore.red_flag_table(postings(), "fraudulent", 1, min_count=1).set_index("red flag")
    logo = t.loc["No company logo"]
    assert logo["postings with flag"] == 3
    assert round(logo["scam rate with flag"], 3) == round(2 / 3, 3)
    assert logo["scam rate without flag"] == 0.0
    assert round(logo["times as likely"], 2) == round((2 / 3) / 0.2, 2)
    # salary_range is missing everywhere, so that flag can't be judged and is skipped
    assert "Salary listed" not in t.index
    # a flag on a single posting tops the list only when tiny groups are allowed
    assert explore.red_flag_table(postings(), "fraudulent", 1, min_count=1).iloc[0]["red flag"] == "Remote work offered"
    assert explore.red_flag_table(postings(), "fraudulent", 1, min_count=2).iloc[0]["red flag"] == "No company logo"


def test_red_flags_hide_rare_flags_by_default():
    assert explore.red_flag_table(postings(), "fraudulent", 1).empty  # every flag is on < 20 postings


def test_red_flags_skip_missing_columns():
    df = pd.DataFrame({"fraudulent": [0, 1]})
    assert explore.red_flag_table(df, "fraudulent", 1).empty


def test_category_columns_prefers_known_ones_and_skips_free_text():
    df = explore.add_derived(postings())
    cols = explore.category_columns(df, "fraudulent")
    assert cols[:2] == ["industry", "country"]
    assert "fraudulent" not in cols


def test_rate_by_category_hides_small_groups():
    by = explore.rate_by_category(postings(), "industry", "fraudulent", 1, min_count=5)
    assert by["category"].tolist() == ["Education"]
    by = explore.rate_by_category(postings(), "industry", "fraudulent", 1, min_count=1)
    assert by.iloc[0]["category"] == "Oil & Energy"
    assert by.iloc[0]["scam rate"] == 0.5


def test_phrase_table_matches_scam_phrases():
    t = explore.phrase_table(postings(), "fraudulent", 1, min_count=1).set_index("phrase")
    assert t.loc["data entry", "postings with phrase"] == 1  # in title and description, counted once
    assert t.loc["earn / make money", "in scam postings"] == 1.0
    assert t.loc["earn / make money", "scam rate"] == 1.0
    assert "apply now / urgent" not in t.index  # never appears


def test_phrase_table_min_count():
    assert explore.phrase_table(postings(), "fraudulent", 1, min_count=50).empty


def test_text_length_by_class():
    lengths = explore.text_length_by_class(postings(), "description", "fraudulent", 1)
    assert lengths == {"scam": 5.0, "real": 4.0}


def test_unlabeled_rows_are_ignored():
    df = postings()
    df.loc[9, "fraudulent"] = None
    assert explore.overall_rate(df, "fraudulent", 1) == 2 / 9


def test_rate_bars_builds_a_chart():
    t = explore.red_flag_table(postings(), "fraudulent", 1, min_count=1)
    spec = charts.rate_bars(t, "red flag", "scam rate with flag", 0.2, count="postings with flag").to_dict()
    assert len(spec["layer"]) == 4


def test_score_dots_puts_best_model_on_top():
    df = pd.DataFrame({"model": ["A", "B", "C"], "auc": [0.98, 0.99, 0.97], "sd": [0.01, 0.001, 0.002]})
    spec = charts.score_dots(df, "model", "auc", "sd").to_dict()
    sorts = [layer["encoding"]["y"]["sort"] for layer in spec["layer"]]
    assert all(s == ["B", "A", "C"] for s in sorts)


def test_theme_colors_pick_light_or_dark():
    assert charts.theme_colors("dark") is charts.DARK
    assert charts.theme_colors("light") is charts.LIGHT
    assert charts.theme_colors("something else") is charts.LIGHT


def test_charts_use_dark_text_colors_in_dark_mode(monkeypatch):
    monkeypatch.setattr(charts, "theme_colors", lambda mode=None: charts.DARK)
    df = pd.DataFrame({"flag": ["a", "b"], "rate": [0.2, 0.1], "n": [30, 40]})
    spec = str(charts.rate_bars(df, "flag", "rate", 0.15, count="n").to_dict())
    assert charts.DARK["text"] in spec and charts.LIGHT["text"] not in spec
