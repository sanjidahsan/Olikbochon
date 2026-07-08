# Bengali Hallucination Detection
## অলীকবচন Datathon 2.0 — Team Submission

---

## Overview

This repository contains all code for our Bengali hallucination detection system.
We fine-tune BanglaBERT and XLM-R on the competition dataset and use a soft-vote
ensemble for final predictions. Target metric: **Macro-F1 ≥ 0.72**.

---

## Quick Setup

```bash
# 1. Clone the repository
git clone <repo_url>
cd bengali-hallucination

# 2. Install dependencies (Python 3.10+)
pip install -r requirements.txt

# 3. Download competition data and place in data/raw/
#    Files needed: dataset_samples.json, test.csv, sample_submission.csv

# 4. Verify setup
python src/config.py
python src/data_loader.py
python src/preprocessing.py
```

---

## Running Predictions (Phase 2 / Offline)

### Option 1 — Kaggle Notebook (Phase 2 evaluation)

1. Upload this notebook to Kaggle: `final_solution.ipynb`
2. Attach the `my-models` Kaggle Dataset (contains model weights)
3. Set GPU accelerator (P100 or T4)
4. **Disable internet** in Notebook Settings
5. Click "Run All"
6. Output: `/kaggle/working/submission.csv` (5000 rows, columns: id, label)

**Estimated runtime: 2–3 hours on P100.**

### Option 2 — Local CLI (`src/predict.py`)

```bash
python src/predict.py \
    --test-file data/raw/test.csv \
    --banglabert-path checkpoints/final/banglabert.pt \
    --banglabert-tokenizer checkpoints/final/banglabert_tokenizer \
    --xlmr-path checkpoints/final/xlmr.pt \
    --xlmr-tokenizer checkpoints/final/xlmr_tokenizer \
    --output submissions/submission.csv \
    --threshold 0.45
```

---

## Model Weights

Model weights are stored as a **private Kaggle Dataset** (`my-models`), NOT in this repository.

| File | Description | Size (approx.) |
|------|-------------|----------------|
| `banglabert.pt` | BanglaBERT fine-tuned state_dict | ~400 MB |
| `xlmr.pt` | XLM-R fine-tuned state_dict | ~1.1 GB |
| `banglabert_tokenizer/` | Saved BanglaBERT tokenizer | ~3 MB |
| `xlmr_tokenizer/` | Saved XLM-R tokenizer | ~5 MB |

---

## Project Structure

```
bengali-hallucination/
├── src/
│   ├── config.py          ← Central config (all paths + hyperparameters)
│   ├── data_loader.py     ← load_sample(), load_test(), validate_submission()
│   ├── preprocessing.py   ← build_bert_input(), tokenize_batch(), get_text_features()
│   ├── predict.py         ← CLI offline prediction script
│   ├── evaluate.py        ← compute_macro_f1(), compute_metrics()
│   └── ensemble.py        ← soft_vote() [maintained by M4]
├── notebooks/             ← Experimental notebooks (outputs stripped)
├── data/raw/              ← Competition data (NOT committed to git)
├── checkpoints/final/     ← Final model weights (NOT committed to git)
├── submissions/
│   └── tracker.md         ← All Phase 1 submission results
├── experiments/
│   └── runs.json          ← All experiment logs
├── paper/                 ← Competition paper (4-page ACL format)
├── final_solution.ipynb   ← Phase 2 offline notebook (main submission artifact)
├── requirements.txt       ← Pinned Python dependencies
└── README.md              ← This file
```

---

## Ensemble Configuration

| Parameter | Value |
|-----------|-------|
| BanglaBERT weight | ← From M4 (Day 12) |
| XLM-R weight | ← From M4 (Day 12) |
| Classification threshold | ← From M4 (Day 12) |
| Method | Soft-vote (probability averaging) |

---

## Submission Validation

Before every Kaggle submission:
```bash
python scripts/validate_submission.py --file <submission.csv>
```

Checks: columns=[id,label], 5000 rows, integer labels 0/1, no NaN.

---

## Team

| Member | Role |
|--------|------|
| M1 | Research Lead — EDA, feature engineering, paper |
| M2 | Model Lead — BanglaBERT, XLM-R training |
| M3 | Code Architect — Infrastructure, submissions, Phase 2 notebook |
| M4 | Ensemble Lead — NLI scoring, ensemble optimisation |
