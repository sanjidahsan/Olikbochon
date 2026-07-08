#!/usr/bin/env python3
"""
scripts/log_run.py — Append a new experiment run to experiments/runs.json.

Usage:
    python scripts/log_run.py \\
        --model banglabert_fold5 \\
        --cv-f1 0.7234 \\
        --lb-score 0.7189 \\
        --lr 2e-5 --epochs 5 --max-len 512 --batch-size 16 \\
        --oof-path data/processed/oof/banglabert_oof.npy \\
        --notes "5-fold CV, no augmentation"
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA


def main() -> None:
    parser = argparse.ArgumentParser(description="Log an experiment run to runs.json.")
    parser.add_argument("--model", required=True, help="Model name/descriptor")
    parser.add_argument("--cv-f1", type=float, default=None, help="CV macro F1 score")
    parser.add_argument("--lb-score", type=float, default=None, help="Kaggle LB score")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--max-len", type=int, default=None, help="Max sequence length")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--oof-path", default=None, help="Path to OOF probability .npy")
    parser.add_argument("--submission-file", default=None, help="Submission CSV filename")
    parser.add_argument("--notes", default="", help="Free-text notes")
    args = parser.parse_args()

    runs_path = DATA.runs_json
    if not runs_path.exists():
        print(f"ERROR: {runs_path} not found. Run from repo root.")
        sys.exit(1)

    with open(runs_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    n_existing = len(data["runs"])
    run_id = f"run_{n_existing:03d}"

    new_run = {
        "id": run_id,
        "model": args.model,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "cv_macro_f1": args.cv_f1,
        "lb_score": args.lb_score,
        "params": {
            "lr": args.lr,
            "epochs": args.epochs,
            "max_len": args.max_len,
            "batch_size": args.batch_size,
        },
        "oof_proba_path": args.oof_path,
        "submission_file": args.submission_file,
        "notes": args.notes,
    }

    data["runs"].append(new_run)

    with open(runs_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Logged {run_id}: {args.model} | CV={args.cv_f1} | LB={args.lb_score}")


if __name__ == "__main__":
    main()
