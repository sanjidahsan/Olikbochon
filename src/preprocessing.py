"""
src/preprocessing.py — Shared text preprocessing utilities.

PUBLIC API (stable — do not change signatures without team notification):
    build_bert_input(row, sep)          → str
    tokenize_batch(texts, tokenizer, max_len) → dict[str, Tensor]
    get_text_features(df)               → np.ndarray of shape (n_rows, 7)

Bengali Unicode passes through unchanged. All functions are pure (no side effects).
M2 imports build_bert_input and tokenize_batch for fine-tuning.
M4 imports get_text_features for the NLI feature pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA, MODEL


def build_bert_input(row: Dict[str, Any], sep: str = "[SEP]") -> str:
    context = str(row["context"]).strip()
    claim = str(row["claim"]).strip()
    return f"{context} {sep} {claim}"


def tokenize_batch(
    texts: list[str],
    tokenizer: Any,
    max_len: int = MODEL.banglabert_max_len,
) -> Dict[str, "torch.Tensor"]:
    encoding = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
        return_attention_mask=True,
        return_token_type_ids=True,
    )
    return dict(encoding)


def get_text_features(df: pd.DataFrame) -> np.ndarray:
    required = {"context", "claim"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"get_text_features requires columns {required}. Missing: {missing}")

    contexts = df["context"].astype(str).values
    claims = df["claim"].astype(str).values
    n = len(df)

    features = np.zeros((n, 7), dtype=np.float32)

    for i, (ctx, clm) in enumerate(zip(contexts, claims)):
        ctx_len = float(len(ctx))
        clm_len = float(len(clm))
        ctx_words = set(ctx.lower().split())
        clm_words = set(clm.lower().split())

        union = ctx_words | clm_words
        intersection = ctx_words & clm_words
        jaccard = float(len(intersection)) / float(len(union)) if union else 0.0

        features[i, 0] = ctx_len
        features[i, 1] = clm_len
        features[i, 2] = float(len(ctx.split()))
        features[i, 3] = float(len(clm.split()))
        features[i, 4] = clm_len / (ctx_len + 1e-9)
        features[i, 5] = jaccard
        features[i, 6] = 1.0 if clm.strip() in ctx else 0.0

    assert not np.isnan(features).any(), "NaN found in text features"
    assert not np.isinf(features).any(), "Inf found in text features"

    return features


if __name__ == "__main__":
    print("=" * 60)
    print("preprocessing.py self-test")
    print("=" * 60)

    test_row = {"context": "বাংলাদেশ একটি দেশ", "claim": "এটি সঠিক"}
    result = build_bert_input(test_row)
    assert "বাংলাদেশ" in result
    assert "[SEP]" in result
    print(f"build_bert_input : {result!r} ✓")

    sample_df = pd.DataFrame([
        {"context": "বাংলাদেশ একটি দেশ। এটি দক্ষিণ এশিয়ায় অবস্থিত।", "claim": "বাংলাদেশ এশিয়ায় আছে"},
        {"context": "The cat sat on the mat.", "claim": "A cat is on a mat."},
        {"context": "Short.", "claim": "Short."},
    ])
    feats = get_text_features(sample_df)
    assert feats.shape == (3, 7), f"Expected (3, 7), got {feats.shape}"
    assert not np.isnan(feats).any()
    print(f"get_text_features: shape={feats.shape} ✓")

    if DATA.train_file.exists():
        from src.data_loader import load_sample
        train_df = load_sample()
        real_feats = get_text_features(train_df)
        print(f"Real features    : shape={real_feats.shape}, min={real_feats.min():.4f}, max={real_feats.max():.4f} ✓")
        assert real_feats.shape == (DATA.train_expected_rows, 7)
    else:
        print("SKIP real data test — dataset_samples.json not yet downloaded.")

    print("preprocessing.py OK.")
