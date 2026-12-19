# Evaluation Report – SMS Spam Detection

## Run Metadata
- **Timestamp (UTC):** 2026-12-19T06:13:44+00:00
- **Seed:** 42
- **Train / Test samples:** 4459 / 1115
- **Decision threshold P(spam):** 0.5
- **Served model:** `logreg`

## Model Comparison

| Model | Precision (spam) | Recall (spam) | F1 (spam) | Specificity (ham) | ROC-AUC | PR-AUC | Log Loss | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `logreg` | 0.9926 | 0.8993 | **0.9437** | 0.9990 | 0.9922 | 0.9797 | 0.0530 | 0.9857 |
| `naive_bayes` | 0.9779 | 0.8926 | **0.9333** | 0.9969 | 0.9886 | 0.9712 | 0.0577 | 0.9830 |

## Confusion Matrix Breakdown

| Model | TN (`ham→ham`) | FP (`ham→spam`) | FN (`spam→ham`) | TP (`spam→spam`) |
|---|---:|---:|---:|---:|
| `logreg` | 965 | 1 | 15 | 134 |
| `naive_bayes` | 963 | 3 | 16 | 133 |

## Threshold Sensitivity (`logreg`)

| Threshold | Precision (spam) | Recall (spam) | F1 (spam) | FP (`ham→spam`) | FN (`spam→ham`) |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.9720 | 0.9329 | **0.9521** | 4 | 10 |
| 0.40 | 0.9786 | 0.9195 | **0.9481** | 3 | 12 |
| 0.50 | 0.9926 | 0.8993 | **0.9437** | 1 | 15 |
| 0.60 | 1.0000 | 0.8859 | **0.9395** | 0 | 17 |

## Learning Curve (`logreg`)

| Train % | Train rows | Spam rows | Precision (spam) | Recall (spam) | F1 (spam) | PR-AUC |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 1114 | 149 | 1.0000 | 0.8322 | **0.9084** | 0.9695 |
| 50% | 2229 | 299 | 1.0000 | 0.8993 | **0.9470** | 0.9785 |
| 75% | 3344 | 448 | 0.9926 | 0.8993 | **0.9437** | 0.9786 |
| 100% | 4459 | 598 | 0.9926 | 0.8993 | **0.9437** | 0.9797 |

## Summary
- Highest **F1 (spam)**: `logreg` (0.9437, PR-AUC=0.9797, ROC-AUC=0.9922).
- Configured serving model: `logreg`.
- Promotion gate (`f1_spam`): **PROMOTED** — Candidate delta +0.0000 >= min_delta 0.0000 -> promote.
