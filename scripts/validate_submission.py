#!/usr/bin/env python3
"""
scripts/validate_submission.py — Validate a prediction CSV before submitting to Kaggle.

Usage:
    python scripts/validate_submission.py --file submissions/sub_001.csv
    python scripts/validate_submission.py --file sub.csv --expected-rows 5000

Exit code 0 = valid. Exit code 1 = invalid (with error message).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA
from src.data_loader import validate_submission


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate a Kaggle submission CSV before uploading."
    )
    parser.add_argument(
        "--file", "-f",
        required=True,
        help="Path to submission CSV file.",
    )
    parser.add_argument(
        "--expected-rows", "-n",
        type=int,
        default=DATA.test_expected_rows,
        help=f"Expected row count (default: {DATA.test_expected_rows}).",
    )
    args = parser.parse_args()

    csv_path = Path(args.file)
    if not csv_path.exists():
        print(f"ERROR: File not found: {csv_path}")
        return 1

    print(f"Validating: {csv_path}")
    try:
        df = pd.read_csv(csv_path)
        validate_submission(df, expected_rows=args.expected_rows)
        print(f"VALID — {len(df)} rows, labels: {df['label'].value_counts().to_dict()}")
        return 0
    except Exception as e:
        print(f"INVALID — {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
