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
    at = AppTest.from_file(str(page)).run(timeout=30)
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


def test_placeholder_page_sees_shared_data():
    at = AppTest.from_file(str(ROOT / "app_pages" / "5_model.py"))
    at.session_state["data"] = pd.DataFrame({"a": [1, 2, 3]})
    at.run(timeout=30)
    assert any("3 rows" in c.value for c in at.caption)
