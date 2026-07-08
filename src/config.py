"""
src/config.py — Central configuration for bengali-hallucination project.
Single source of truth for ALL paths, hyperparameters, and constants.

STABILITY CONTRACT: This file's public dataclass fields must not be removed.
New fields may be added. Notify team before any breaking change.

Usage:
    from src.config import DATA, MODEL, TRAIN, ENSEMBLE
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Root paths — resolve relative to this file so imports work from any cwd
# ─────────────────────────────────────────────────────────────────────────────
_REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DataConfig:
    """File system paths for all data assets.

    All members import DATA to get consistent paths.
    Never hardcode paths elsewhere in the codebase.
    """

    # Raw competition data (downloaded from Kaggle, never committed to git)
    raw_dir: Path = _REPO_ROOT / "data" / "raw"
    train_file: Path = _REPO_ROOT / "data" / "raw" / "dataset_samples.json"
    test_file: Path = _REPO_ROOT / "data" / "raw" / "test.csv"
    sample_submission_file: Path = _REPO_ROOT / "data" / "raw" / "sample_submission.csv"

    # Processed / intermediate data
    processed_dir: Path = _REPO_ROOT / "data" / "processed"
    oof_dir: Path = _REPO_ROOT / "data" / "processed" / "oof"

    # Submissions
    submissions_dir: Path = _REPO_ROOT / "submissions"
    tracker_file: Path = _REPO_ROOT / "submissions" / "tracker.md"

    # Checkpoints
    checkpoints_dir: Path = _REPO_ROOT / "checkpoints"
    final_checkpoints_dir: Path = _REPO_ROOT / "checkpoints" / "final"

    # Model weight filenames (relative to final_checkpoints_dir)
    banglabert_weights: str = "banglabert.pt"
    xlmr_weights: str = "xlmr.pt"
    banglabert_tokenizer_dir: str = "banglabert_tokenizer"
    xlmr_tokenizer_dir: str = "xlmr_tokenizer"

    # Experiments
    experiments_dir: Path = _REPO_ROOT / "experiments"
    runs_json: Path = _REPO_ROOT / "experiments" / "runs.json"

    # Expected data shape
    train_expected_rows: int = 299
    test_expected_rows: int = 5000

    # Label constants
    label_col: str = "label"
    id_col: str = "id"
    valid_labels: tuple = (0, 1)

    # Required submission columns (in order)
    submission_columns: tuple = ("id", "label")

    def __post_init__(self) -> None:
        """Ensure critical output directories exist at import time."""
        for d in [
            self.processed_dir,
            self.oof_dir,
            self.submissions_dir,
            self.checkpoints_dir,
            self.final_checkpoints_dir,
            self.experiments_dir,
        ]:
            os.makedirs(d, exist_ok=True)


@dataclass(frozen=True)
class ModelConfig:
    """Model identifiers and architecture constants.

    HuggingFace model hub IDs used ONLY during initial download / local save.
    Phase 2 notebook loads from local paths (DATA.final_checkpoints_dir).
    """

    banglabert_model_id: str = "csebuetnlp/banglabert"
    xlmr_model_id: str = "xlm-roberta-base"

    # Architecture
    num_labels: int = 2
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1

    # Inference
    max_seq_len: int = 512
    banglabert_max_len: int = 512
    xlmr_max_len: int = 256

    # Precision
    use_fp16: bool = True          # Use model.half() for P100 runtime budget
    inference_batch_size: int = 16  # Safe for P100 16GB with fp16


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters — M2 owns training; M3 logs results."""

    # Cross-validation
    n_folds: int = 5
    seed: int = 42

    # Optimizer
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1

    # Batch sizes
    train_batch_size: int = 16
    eval_batch_size: int = 32

    # Schedule
    num_epochs: int = 5
    gradient_accumulation_steps: int = 1

    # Early stopping
    early_stopping_patience: int = 2

    # Target metric
    target_metric: str = "macro_f1"
    target_score: float = 0.72  # Competition target


@dataclass(frozen=True)
class EnsembleConfig:
    """Ensemble configuration — M4 provides weights; M3 hardcodes here for Phase 2."""

    # Default weights (M4 provides optimised values after Day 12)
    # Format: (banglabert_weight, xlmr_weight)
    default_weights: tuple = (0.5, 0.5)

    # Final optimised values — UPDATE THESE on Day 12 with M4's output
    # M4 will provide: (banglabert_w, xlmr_w, threshold)
    final_banglabert_weight: float = 0.5   # UPDATE Day 12
    final_xlmr_weight: float = 0.5        # UPDATE Day 12
    best_threshold: float = 0.45          # UPDATE Day 12

    # Strategy
    method: str = "soft_vote"   # soft_vote | hard_vote | stacking


# ─────────────────────────────────────────────────────────────────────────────
# Singleton instances — import these directly
# ─────────────────────────────────────────────────────────────────────────────
DATA = DataConfig()
MODEL = ModelConfig()
TRAIN = TrainConfig()
ENSEMBLE = EnsembleConfig()


if __name__ == "__main__":
    print("=" * 60)
    print("CONFIG SUMMARY — bengali-hallucination")
    print("=" * 60)
    print(f"Repo root       : {_REPO_ROOT}")
    print(f"Train file      : {DATA.train_file}")
    print(f"Test file       : {DATA.test_file}")
    print(f"Runs JSON       : {DATA.runs_json}")
    print(f"Final weights   : {DATA.final_checkpoints_dir}")
    print(f"BanglaBERT id   : {MODEL.banglabert_model_id}")
    print(f"XLM-R id        : {MODEL.xlmr_model_id}")
    print(f"Target Macro-F1 : {TRAIN.target_score}")
    print(f"Ensemble thresh : {ENSEMBLE.best_threshold}")
    print("Config loaded OK.")
