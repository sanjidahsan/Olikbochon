"""
src/predict.py — CLI prediction script for offline inference.

Loads BanglaBERT + XLM-R from local checkpoint paths, runs inference on the
test set, applies soft-vote ensemble, and saves a Kaggle-ready submission CSV.

OFFLINE RULE: This script must work with NO internet access.
              All model paths must be local (no from_pretrained("model-id")).

Usage:
    python src/predict.py \\
        --test-file data/raw/test.csv \\
        --banglabert-path checkpoints/final/banglabert.pt \\
        --banglabert-tokenizer checkpoints/final/banglabert_tokenizer \\
        --xlmr-path checkpoints/final/xlmr.pt \\
        --xlmr-tokenizer checkpoints/final/xlmr_tokenizer \\
        --output submissions/final_submission.csv \\
        --threshold 0.45 \\
        --banglabert-weight 0.5 \\
        --xlmr-weight 0.5

Exit code 0 on success. Raises on any validation failure.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA, MODEL, ENSEMBLE
from src.data_loader import load_test, validate_submission
from src.preprocessing import build_bert_input, tokenize_batch


def load_model_offline(
    checkpoint_path: Path,
    model_config_dir: Path,
    device: torch.device,
    use_fp16: bool = MODEL.use_fp16,
) -> "AutoModelForSequenceClassification":
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_config_dir),
        num_labels=MODEL.num_labels,
        local_files_only=True,
    )
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    if use_fp16:
        model = model.half()
    return model.to(device)


def run_inference(
    df: pd.DataFrame,
    model: "AutoModelForSequenceClassification",
    tokenizer: "AutoTokenizer",
    max_len: int,
    batch_size: int = MODEL.inference_batch_size,
    device: torch.device = None,
) -> np.ndarray:
    if device is None:
        device = next(model.parameters()).device

    texts = [
        build_bert_input(row)
        for row in df[["context", "claim"]].to_dict(orient="records")
    ]

    all_probs: list[float] = []
    n = len(texts)

    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch_texts = texts[start : start + batch_size]
            enc = tokenize_batch(batch_texts, tokenizer, max_len=max_len)
            enc = {k: v.to(device) for k, v in enc.items()}

            logits = model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            all_probs.extend(probs.tolist())

            if (start // batch_size) % 10 == 0:
                pct = min(100, (start + batch_size) / n * 100)
                print(f"  Inference progress: {pct:.0f}%", end="\r", flush=True)

    print()
    return np.array(all_probs, dtype=np.float32)


def generate_submission(
    test_path: str | Path,
    banglabert_checkpoint: str | Path,
    banglabert_tokenizer_dir: str | Path,
    xlmr_checkpoint: str | Path,
    xlmr_tokenizer_dir: str | Path,
    output_path: str | Path,
    threshold: float = ENSEMBLE.best_threshold,
    banglabert_weight: float = ENSEMBLE.final_banglabert_weight,
    xlmr_weight: float = ENSEMBLE.final_xlmr_weight,
) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading test data...")
    test_df = load_test(test_path)
    print(f"Test data: {test_df.shape}")

    print("\nLoading BanglaBERT...")
    t0 = time.time()
    bb_tokenizer = AutoTokenizer.from_pretrained(
        str(banglabert_tokenizer_dir),
        local_files_only=True,
    )
    bb_model = load_model_offline(
        checkpoint_path=Path(banglabert_checkpoint),
        model_config_dir=Path(banglabert_tokenizer_dir),
        device=device,
    )
    print(f"BanglaBERT loaded in {time.time()-t0:.1f}s. Running inference...")
    bb_probs = run_inference(
        test_df, bb_model, bb_tokenizer,
        max_len=MODEL.banglabert_max_len, device=device
    )
    del bb_model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    print("\nLoading XLM-R...")
    t1 = time.time()
    xlmr_tokenizer = AutoTokenizer.from_pretrained(
        str(xlmr_tokenizer_dir),
        local_files_only=True,
    )
    xlmr_model = load_model_offline(
        checkpoint_path=Path(xlmr_checkpoint),
        model_config_dir=Path(xlmr_tokenizer_dir),
        device=device,
    )
    print(f"XLM-R loaded in {time.time()-t1:.1f}s. Running inference...")
    xlmr_probs = run_inference(
        test_df, xlmr_model, xlmr_tokenizer,
        max_len=MODEL.xlmr_max_len, device=device
    )
    del xlmr_model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    total_weight = banglabert_weight + xlmr_weight
    ensemble_probs = (
        banglabert_weight * bb_probs + xlmr_weight * xlmr_probs
    ) / total_weight

    labels = (ensemble_probs >= threshold).astype(int)

    submission_df = pd.DataFrame({
        "id": test_df["id"].values,
        "label": labels,
    })

    validate_submission(submission_df, expected_rows=DATA.test_expected_rows)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(output_path, index=False)

    total_time = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Submission saved: {output_path}")
    print(f"  Rows   : {len(submission_df)}")
    print(f"  Labels : {submission_df['label'].value_counts().to_dict()}")
    print(f"  Threshold: {threshold}")
    print(f"  Runtime: {total_time/60:.1f} min")
    print(f"{'='*60}")

    return submission_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline CLI prediction for অলীকবচন Datathon Phase 2.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--test-file", default=str(DATA.test_file), help="Path to test.csv")
    parser.add_argument("--banglabert-path", default=str(DATA.final_checkpoints_dir / DATA.banglabert_weights))
    parser.add_argument("--banglabert-tokenizer", default=str(DATA.final_checkpoints_dir / DATA.banglabert_tokenizer_dir))
    parser.add_argument("--xlmr-path", default=str(DATA.final_checkpoints_dir / DATA.xlmr_weights))
    parser.add_argument("--xlmr-tokenizer", default=str(DATA.final_checkpoints_dir / DATA.xlmr_tokenizer_dir))
    parser.add_argument("--output", default="submissions/final_submission.csv")
    parser.add_argument("--threshold", type=float, default=ENSEMBLE.best_threshold)
    parser.add_argument("--banglabert-weight", type=float, default=ENSEMBLE.final_banglabert_weight)
    parser.add_argument("--xlmr-weight", type=float, default=ENSEMBLE.final_xlmr_weight)
    args = parser.parse_args()

    generate_submission(
        test_path=args.test_file,
        banglabert_checkpoint=args.banglabert_path,
        banglabert_tokenizer_dir=args.banglabert_tokenizer,
        xlmr_checkpoint=args.xlmr_path,
        xlmr_tokenizer_dir=args.xlmr_tokenizer,
        output_path=args.output,
        threshold=args.threshold,
        banglabert_weight=args.banglabert_weight,
        xlmr_weight=args.xlmr_weight,
    )


if __name__ == "__main__":
    main()
