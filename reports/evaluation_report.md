# Evaluation Report – 3-Class SMS Spam & Smishing Detection

## Run Metadata
- **Timestamp (UTC):** 2026-12-19T08:16:28+00:00
- **Run ID:** `logreg_20261219-081628`
- **Seed:** 42
- **Classes:** `ham`, `spam`, `smishing`
- **Split (Train / Val / Test):** 6366 / 1364 / 1365
- **Threat threshold (`P(spam)+P(smishing)`):** 0.6
- **Served model:** `logreg`
- **Data fingerprint (SHA-256):** `097f0b3bf817088f...`

## Data Cleaning Summary
- Raw input rows: **15765** → Clean unique rows: **9095**
- Exact duplicates removed: **6438**
- Cross-source `uci:spam → smishing` refined: **196**
- Ambiguous label-conflict rows dropped: **232**

## Model Comparison (Held-out Test Set)

| Model | **Macro-F1** | Weighted-F1 | Ham Specificity | Spam F1 | Smishing F1 | ROC-AUC (OvR) | PR-AUC (Macro) | Log Loss | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logreg` | **0.9647** | 0.9743 | 0.9959 | 0.9397 | 0.9598 | 0.9939 | 0.9846 | 0.0975 | 0.9744 |
| `naive_bayes` | **0.9511** | 0.9648 | 0.9946 | 0.9181 | 0.9413 | 0.9896 | 0.9763 | 0.1580 | 0.9648 |

## Per-Class Breakdown (`logreg` on Test Set)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `ham` | 0.9932 | 0.9959 | **0.9946** | 734 |
| `spam` | 0.9364 | 0.9431 | **0.9397** | 281 |
| `smishing` | 0.9653 | 0.9543 | **0.9598** | 350 |

## 3x3 Confusion Matrix (`logreg` on Test Set)

| True \ Pred | `ham` | `spam` | `smishing` |
|---|---:|---:|---:|
| **`ham`** | 731 | 2 | 1 |
| **`spam`** | 5 | 265 | 11 |
| **`smishing`** | 0 | 16 | 334 |

## Validation Threshold Sensitivity (`logreg`)

| Threshold | **Macro-F1** | Ham Specificity | Spam F1 | Smishing F1 | Ham FP | Threat FN |
|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | **0.9455** | 0.9836 | 0.9097 | 0.9364 | 12 | 2 |
| 0.40 | **0.9469** | 0.9877 | 0.9127 | 0.9364 | 9 | 3 |
| 0.50 | **0.9476** | 0.9891 | 0.9127 | 0.9377 | 8 | 3 |
| 0.60 | **0.9504** | 0.9959 | 0.9156 | 0.9403 | 3 | 4 |

## Learning Curve (`logreg`)

| Train % | Train rows | Spam rows | Smishing rows | **Macro-F1** | Ham Specificity | PR-AUC (Macro) |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 1591 | 328 | 408 | **0.9322** | 0.9932 | 0.9538 |
| 50% | 3183 | 657 | 816 | **0.9456** | 0.9932 | 0.9660 |
| 75% | 4774 | 985 | 1224 | **0.9524** | 0.9959 | 0.9757 |
| 100% | 6366 | 1313 | 1632 | **0.9647** | 0.9959 | 0.9846 |

## Summary
- Highest **Macro-F1**: `logreg` (0.9647, Ham Specificity=0.9959, PR-AUC=0.9846).
- Configured serving model: `logreg`.
- Promotion gate (`macro_f1`): **PROMOTED** — Candidate delta +0.0000 >= min_delta 0.0000 -> promote.
