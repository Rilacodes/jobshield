import pandas as pd
import pytest

from src import data


def test_reads_comma_separated():
    df = data.read_csv_bytes(b"job_id,title,fraudulent\n1,Analyst,0\n2,Clerk,1\n")
    assert df.shape == (2, 3)
    assert list(df.columns) == ["job_id", "title", "fraudulent"]


def test_reads_semicolons_with_decimal_commas():
    df = data.read_csv_bytes(b"title;salary\nAnalyst;3,50\nClerk;12,75\n")
    assert df["salary"].tolist() == [3.5, 12.75]


def test_reads_latin1_text():
    raw = "title,city\nCaf\xe9 manager,Montr\xe9al\n".encode("latin-1")
    df = data.read_csv_bytes(raw)
    assert df.loc[0, "city"] == "Montréal"


def test_strips_utf8_bom():
    df = data.read_csv_bytes("﻿title,x\nA,1\n".encode("utf-8"))
    assert list(df.columns) == ["title", "x"]


def test_empty_file_raises():
    with pytest.raises(ValueError):
        data.read_csv_bytes(b"   \n")


def test_missing_sample_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_sample(tmp_path / "nope.csv")


def test_load_sample_from_path(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text("job_id,fraudulent\n1,0\n2,1\n")
    assert data.load_sample(path).shape == (2, 2)


def test_detects_id_columns():
    df = pd.DataFrame({"job_id": [1, 2, 3], "title": ["a", "b", "c"], "dept_id": [1, 1, 2]})
    assert data.likely_id_columns(df) == ["job_id"]


def test_summary_counts_missing_and_classes():
    df = pd.DataFrame(
        {
            "job_id": [1, 2, 3, 4],
            "salary_range": [None, "40-50k", None, None],
            "fraudulent": [0, 0, 0, 1],
        }
    )
    s = data.summarize(df)
    assert (s.n_rows, s.n_cols) == (4, 3)
    assert s.missing_cells == 3
    assert s.missing_by_column.loc[0, "column"] == "salary_range"
    assert s.missing_by_column.loc[0, "missing %"] == 75.0
    balance = dict(zip(s.class_balance["fraudulent"], s.class_balance["count"]))
    assert balance == {0: 3, 1: 1}
    assert s.likely_id_columns == ["job_id"]


def test_summary_without_target():
    s = data.summarize(pd.DataFrame({"a": [1, 2]}))
    assert s.class_balance is None
    assert s.missing_by_column.empty


def test_load_sample_reads_gzip(tmp_path):
    import gzip
    path = tmp_path / "sample.csv.gz"
    path.write_bytes(gzip.compress(b"job_id,fraudulent\n1,0\n2,1\n3,0\n"))
    df = data.load_sample(path)
    assert df.shape == (3, 2) and df["fraudulent"].sum() == 1


def test_committed_sample_is_available():
    # The compressed EMSCAD copy ships with the repo, so the deployed app always has the sample.
    assert data.SAMPLE_PATH_GZ.is_file()
    assert data.sample_available()


def test_read_csv_bytes_handles_latin1_and_semicolons():
    raw = "name;salary\nCafé clerk;3,50\nRésumé writer;4,25\n".encode("latin-1")
    df = data.read_csv_bytes(raw)
    assert list(df.columns) == ["name", "salary"]
    assert df["name"].iloc[0] == "Café clerk"
    assert df["salary"].tolist() == [3.5, 4.25]
