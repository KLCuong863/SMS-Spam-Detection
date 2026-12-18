# Evaluation Report – SMS Spam Detection

## Run Metadata
- **Timestamp (UTC):** 2026-12-18T04:39:19+00:00
- **Seed:** 42
- **Train / Test samples:** 4459 / 1115
- **Decision threshold P(spam):** 0.5
- **Served model:** `logreg`

## Model Comparison

| Model | Precision (spam) | Recall (spam) | F1 (spam) | Specificity (ham) | ROC-AUC | PR-AUC | Log Loss | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `logreg` | 0.9926 | 0.8993 | **0.9437** | 0.9990 | 0.9918 | 0.9792 | 0.0538 | 0.9857 |
| `naive_bayes` | 0.9779 | 0.8926 | **0.9333** | 0.9969 | 0.9882 | 0.9693 | 0.0599 | 0.9830 |

## Confusion Matrix Breakdown

| Model | TN (`ham→ham`) | FP (`ham→spam`) | FN (`spam→ham`) | TP (`spam→spam`) |
|---|---:|---:|---:|---:|
| `logreg` | 965 | 1 | 15 | 134 |
| `naive_bayes` | 963 | 3 | 16 | 133 |

## Summary
- Highest **F1 (spam)**: `logreg` (0.9437, PR-AUC=0.9792, ROC-AUC=0.9918).
- Configured serving model: `logreg`.
