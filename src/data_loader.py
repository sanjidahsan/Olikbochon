"""
src/data_loader.py — Shared data loading utilities.

PUBLIC API (stable — do not change signatures without team notification):
    load_sample(path)           → pd.DataFrame  (train/validation data, 299 rows)
    load_test(path)             → pd.DataFrame  (test data, 5000 rows)
    validate_dataframe(df, require_labels) → None  (raises ValueError on failure)

Bengali Unicode passes through unchanged. BOM characters and JSON trailing
commas are handled transparently.

All members (M2, M4) import from this module. See src/config.py for paths.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Allow running from repo root or from within src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _strip_bom(text: str) -> str:
    """Remove UTF-8 BOM character if present at start of string."""
    return text.lstrip("\ufeff")


def _fix_trailing_commas(text: str) -> str:
    """Remove trailing commas before closing brackets/braces (invalid JSON)."""
    text = re.sub(r",\s*\]", "]", text)
    text = re.sub(r",\s*\}", "}", text)
    return text


def _read_json_robust(path: Path) -> list[dict]:
    """Read a JSON file with BOM stripping and trailing-comma fixing."""
    raw = path.read_text(encoding="utf-8-sig")
    raw = _fix_trailing_commas(raw)
    return json.loads(raw)


def _coerce_label(series: pd.Series) -> pd.Series:
    """Coerce label column to integer (0 or 1). Raises on invalid values."""
    coerced = pd.to_numeric(series, errors="coerce").astype("Int64")
    if coerced.isna().any():
        bad = series[coerced.isna()].unique()
        raise ValueError(f"Non-numeric labels found: {bad}")
    invalid = ~coerced.isin([0, 1])
    if invalid.any():
        bad = coerced[invalid].unique()
        raise ValueError(f"Labels must be 0 or 1, found: {bad}")
    return coerced.astype(int)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def load_sample(path: Optional[str | Path] = None) -> pd.DataFrame:
    """Load training / sample data from dataset_samples.json.

    Args:
        path: Path to JSON file. Defaults to DATA.train_file from config.

    Returns:
        pd.DataFrame with columns: [id, context, claim, label]

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required columns are missing or labels are invalid.
    """
    path = Path(path) if path else DATA.train_file
    if not path.exists():
        raise FileNotFoundError(
            f"Training data not found at {path}. "
            "Download from Kaggle competition page and place in data/raw/."
        )

    records = _read_json_robust(path)
    df = pd.DataFrame(records)

    col_map = {}
    for col in df.columns:
        lower = col.lower().strip()
        if lower in ("context", "passage", "paragraph"):
            col_map[col] = "context"
        elif lower in ("claim", "hypothesis", "statement"):
            col_map[col] = "claim"
        elif lower in ("label", "target", "class"):
            col_map[col] = "label"
    df = df.rename(columns=col_map)

    if "id" not in df.columns:
        df.insert(0, "id", range(len(df)))

    validate_dataframe(df, require_labels=True)
    df["label"] = _coerce_label(df["label"])

    return df.reset_index(drop=True)


def load_test(path: Optional[str | Path] = None) -> pd.DataFrame:
    """Load test data from test.csv.

    Args:
        path: Path to CSV file. Defaults to DATA.test_file from config.

    Returns:
        pd.DataFrame with columns: [id, context, claim]

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required columns are missing.
    """
    path = Path(path) if path else DATA.test_file
    if not path.exists():
        raise FileNotFoundError(
            f"Test data not found at {path}. "
            "Download from Kaggle competition page and place in data/raw/."
        )

    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype={"id": int},
    )

    df.columns = [c.lower().strip() for c in df.columns]

    validate_dataframe(df, require_labels=False)

    return df.reset_index(drop=True)


def validate_dataframe(
    df: pd.DataFrame,
    require_labels: bool = True,
) -> None:
    """Validate that a dataframe meets competition schema requirements.

    Args:
        df: DataFrame to validate.
        require_labels: If True, 'label' column must be present and valid.

    Raises:
        ValueError: Detailed message describing the first failing check.
    """
    required_text = {"context", "claim"}
    missing = required_text - set(df.columns)
    if missing:
        raise ValueError(
            f"DataFrame missing required columns: {missing}. "
            f"Found: {list(df.columns)}"
        )

    for col in ["context", "claim"]:
        n_null = df[col].isna().sum()
        if n_null > 0:
            raise ValueError(
                f"Column '{col}' has {n_null} NaN values. "
                "Check data loading — Bengali text should never be null."
            )

    for col in ["context", "claim"]:
        n_empty = (df[col].astype(str).str.strip() == "").sum()
        if n_empty > 0:
            raise ValueError(
                f"Column '{col}' has {n_empty} empty strings. "
                "These rows may cause tokenisation failures."
            )

    if require_labels:
        if "label" not in df.columns:
            raise ValueError(
                "Column 'label' is required but not found. "
                f"Available columns: {list(df.columns)}"
            )
        label_nans = df["label"].isna().sum()
        if label_nans > 0:
            raise ValueError(f"'label' column has {label_nans} NaN values.")

        unique_labels = set(df["label"].unique())
        if not unique_labels.issubset({0, 1}):
            raise ValueError(
                f"'label' column must contain only 0 or 1. Found: {unique_labels}"
            )


def validate_submission(submission_df: pd.DataFrame, expected_rows: int = 5000) -> None:
    """Validate a Kaggle submission DataFrame before uploading.

    Args:
        submission_df: DataFrame with exactly [id, label] columns.
        expected_rows: Expected number of rows (default 5000 for test set).

    Raises:
        ValueError: Detailed message on the first failing check.
    """
    expected_cols = list(DATA.submission_columns)
    if list(submission_df.columns) != expected_cols:
        raise ValueError(
            f"Submission must have columns {expected_cols} in that order. "
            f"Got: {list(submission_df.columns)}"
        )

    if len(submission_df) != expected_rows:
        raise ValueError(
            f"Submission must have {expected_rows} rows. Got: {len(submission_df)}"
        )

    if submission_df.isna().any().any():
        raise ValueError("Submission contains NaN values. All 5000 rows must be predicted.")

    if not pd.api.types.is_integer_dtype(submission_df["label"]):
        raise ValueError(
            "Submission 'label' column must be integer dtype (not float). "
            "Use: df['label'] = df['label'].astype(int)"
        )

    unique_labels = set(submission_df["label"].unique())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(
            f"Submission labels must be 0 or 1 only. Found: {unique_labels}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Self-test (run directly to verify)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("data_loader.py self-test")
    print("=" * 60)

    print(f"Train file : {DATA.train_file}")
    print(f"Test file  : {DATA.test_file}")

    if DATA.train_file.exists():
        train_df = load_sample()
        print(f"Train data : {train_df.shape} — columns: {list(train_df.columns)}")
        print(f"  Labels   : {train_df['label'].value_counts().to_dict()}")
        print(f"  Nulls    : {train_df.isna().sum().to_dict()}")
    else:
        print("SKIP load_sample — data/raw/dataset_samples.json not yet downloaded.")

    if DATA.test_file.exists():
        test_df = load_test()
        print(f"Test data  : {test_df.shape} — columns: {list(test_df.columns)}")
    else:
        print("SKIP load_test — data/raw/test.csv not yet downloaded.")

    print("data_loader.py OK.")
