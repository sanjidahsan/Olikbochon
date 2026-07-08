"""
src/evaluate.py — Shared evaluation utilities.

PUBLIC API:
    compute_macro_f1(y_true, y_pred)        → float
    compute_metrics(y_true, y_pred, y_prob) → dict
    evaluate_submission(pred_path, true_path) → dict

Used by M1 for paper results, M2 for cross-validation, M3 for submission logging.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA


def compute_macro_f1(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def compute_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    y_prob: Optional[np.ndarray] = None,
) -> dict:
    metrics: dict = {
        "macro_f1": compute_macro_f1(y_true, y_pred),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_class0": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_class1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    if y_prob is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            metrics["roc_auc"] = None

    return metrics


def evaluate_submission(
    pred_path: str | Path,
    true_path: str | Path,
) -> dict:
    pred_df = pd.read_csv(pred_path)
    true_df = pd.read_csv(true_path)

    merged = true_df.merge(pred_df, on="id", suffixes=("_true", "_pred"))
    y_true = merged["label_true"].values
    y_pred = merged["label_pred"].values

    return compute_metrics(y_true, y_pred)


if __name__ == "__main__":
    print("=" * 60)
    print("evaluate.py self-test")
    print("=" * 60)

    y_true = [0, 0, 1, 1, 0, 1, 0, 1]
    y_pred = [0, 1, 1, 1, 0, 0, 0, 1]
    y_prob = [0.1, 0.7, 0.8, 0.9, 0.2, 0.4, 0.15, 0.85]

    metrics = compute_metrics(y_true, y_pred, y_prob)
    print(f"Macro F1   : {metrics['macro_f1']:.4f}")
    print(f"ROC AUC    : {metrics['roc_auc']:.4f}")
    print(f"Confusion  : {metrics['confusion_matrix']}")
    assert metrics["macro_f1"] > 0, "F1 should be > 0 for this example"
    print("evaluate.py OK.")
