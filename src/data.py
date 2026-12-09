"""Loading and summarizing job-posting data.

Kept free of Streamlit so it can be unit-tested and reused by every step.
"""

from __future__ import annotations

import csv
import gzip
import io
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SAMPLE_FILENAME = "fake_job_postings.csv"
SAMPLE_PATH = DATA_DIR / SAMPLE_FILENAME
# Compressed copy committed to the repo, so the deployed app has the sample too.
SAMPLE_PATH_GZ = DATA_DIR / (SAMPLE_FILENAME + ".gz")
TARGET_COLUMN = "fraudulent"


def _sniff_separator(text: str) -> str:
    """Guess the column separator from the first lines of the file."""
    # Only look at the start of the file: splitting the whole file into lines
    # used several hundred MB of memory on the 50 MB EMSCAD sample.
    sample = "\n".join(text[:65536].splitlines()[:20])
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    """Read an uploaded CSV, handling common separators and European decimals.

    Files separated by ';' usually come from European Excel exports that also
    write decimals as '3,50', so the decimal mark follows the separator.
    """
    if not raw or not raw.strip():
        raise ValueError("The file is empty.")
    # Guess the separator from the start of the file only, then let pandas read the bytes
    # directly. Decoding the whole file into one big string first kept several copies of it
    # in memory at once, which is risky on Streamlit Cloud's 1 GB limit.
    sep = _sniff_separator(raw[:65536].decode("utf-8", errors="ignore"))
    decimal = "," if sep == ";" else "."
    df = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=sep, decimal=decimal, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise ValueError("Could not decode the file as text.")
    if df.shape[1] == 0:
        raise ValueError("No columns were found in the file.")
    return df


def _sample_file(path: Path | None = None) -> Path | None:
    """The sample to use: an explicit path, else the plain CSV, else the committed .csv.gz."""
    candidates = [path] if path is not None else [SAMPLE_PATH, SAMPLE_PATH_GZ]
    return next((p for p in candidates if p.is_file()), None)


def sample_available(path: Path | None = None) -> bool:
    return _sample_file(path) is not None


def load_sample(path: Path | None = None) -> pd.DataFrame:
    """Load the EMSCAD sample dataset from data/ (plain or gzip-compressed CSV)."""
    found = _sample_file(path)
    if found is None:
        name = path.name if path is not None else SAMPLE_FILENAME
        raise FileNotFoundError(f"{name} was not found in data/. See data/README.md for how to get it.")
    raw = found.read_bytes()
    if found.suffix == ".gz":
        raw = gzip.decompress(raw)
    return read_csv_bytes(raw)


@dataclass
class DataSummary:
    n_rows: int
    n_cols: int
    missing_cells: int
    missing_share: float
    missing_by_column: pd.DataFrame
    column_types: pd.DataFrame
    likely_id_columns: list[str]
    class_balance: pd.DataFrame | None


def likely_id_columns(df: pd.DataFrame) -> list[str]:
    """Columns that look like row identifiers: unique for every row and ID-like.

    ID columns carry no predictive information and should be dropped before
    modeling.
    """
    if len(df) < 2:
        return []
    found = []
    for col in df.columns:
        name = str(col).lower()
        looks_like_id = name == "id" or name.endswith("_id") or name.endswith(" id")
        if looks_like_id and df[col].nunique(dropna=False) == len(df):
            found.append(col)
    return found


def summarize(df: pd.DataFrame, target: str = TARGET_COLUMN) -> DataSummary:
    n_rows, n_cols = df.shape
    missing = df.isna().sum()
    missing_cells = int(missing.sum())
    total_cells = n_rows * n_cols
    missing_by_column = (
        pd.DataFrame(
            {
                "column": missing.index,
                "missing": missing.values,
                "missing %": (missing.values / n_rows * 100).round(1) if n_rows else 0.0,
            }
        )
        .query("missing > 0")
        .sort_values("missing", ascending=False)
        .reset_index(drop=True)
    )
    column_types = pd.DataFrame(
        {
            "column": df.columns,
            "type": [str(t) for t in df.dtypes],
            "unique values": [df[c].nunique(dropna=True) for c in df.columns],
        }
    )
    class_balance = None
    if target in df.columns:
        counts = df[target].value_counts(dropna=False)
        class_balance = pd.DataFrame(
            {
                target: counts.index,
                "count": counts.values,
                "share %": (counts.values / n_rows * 100).round(1),
            }
        )
    return DataSummary(
        n_rows=n_rows,
        n_cols=n_cols,
        missing_cells=missing_cells,
        missing_share=(missing_cells / total_cells) if total_cells else 0.0,
        missing_by_column=missing_by_column,
        column_types=column_types,
        likely_id_columns=likely_id_columns(df),
        class_balance=class_balance,
    )
