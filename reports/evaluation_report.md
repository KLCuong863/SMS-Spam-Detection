# Evaluation Report – SMS Spam Detection

## Run Metadata
- **Timestamp (UTC):** 2026-12-17T17:42:00+00:00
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

## Summary
- Highest **F1 (spam)**: `logreg` (0.9437, PR-AUC=0.9797, ROC-AUC=0.9922).
- Configured serving model: `logreg`.
