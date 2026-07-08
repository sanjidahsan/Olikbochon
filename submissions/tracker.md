# Submission Tracker — অলীকবচন Datathon 2.0

**Competition:** অলীকবচন Datathon 2.0 | **Phase 1 Limit:** 4 submissions/day
**Maintained by:** M3 (Code Architect & Submission Lead)
**Update frequency:** Within 30 minutes of each submission result

---

## Phase 1 Submissions

| # | Date | File | Description | CV Macro-F1 | LB Score | LB Δ vs Prev | Selected? | Notes |
|---|------|------|-------------|-------------|----------|--------------|-----------|-------|
| - | Day 1 | — | Baseline (starter notebook) | — | ~0.5456 | +0.0000 | No | Reference only |

---

## Selected Submissions (Phase 1 Final — Days 13–14)

| Sub # | Strategy | CV Macro-F1 | LB Score | Why Selected |
|-------|----------|-------------|----------|--------------|
| TBD | Aggressive (highest LB) | — | — | Best public LB score |
| TBD | Safe (low CV variance) | — | — | Best generalization estimate |

---

## Submission Log (detailed)

### sub_001
- **Date:** Day 5
- **File:** `submissions/sub_001.csv`
- **Model:** [TO FILL — M2 delivers this]
- **CV Macro-F1:** [FROM M2]
- **LB Score:** [FROM KAGGLE]
- **Validated:** [ ]
- **Submitted:** [ ]
- **Notes:**

---

## Daily Limits Used

| Day | Subs Used | Remaining |
|-----|-----------|-----------|
| 1 | 0 | 4 |
| 2 | 0 | 4 |
| 3 | 0 | 4 |
| 4 | 0 | 4 |

> _Add rows as competition progresses_

---

## Validation Checklist (run before every submission)

```bash
python scripts/validate_submission.py --file <path_to_csv>
```

- [ ] Columns: `id`, `label` (exact, in order)
- [ ] Row count: 5000
- [ ] Labels: integer 0 or 1 (not float)
- [ ] No NaN values
- [ ] All IDs match test.csv IDs
