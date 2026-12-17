# KNN Neighbor Vote Tuning (`scripts/tune_knn.py`)

## Experiment Setup
- **Embedding mode:** `api` (Param 2 Embedding only; no trained classifier, LLM, or re-ranker)
- **Reference set:** `data/reference_comments.csv` (`92,660` rows, balanced across 5 languages)
- **Validation sample:** `10,000` rows (`1,000` per label per language, fixed seed `42`)
- **Reference-overlap rows excluded before sampling:** `1`
- **Weighting:** `clip(similarity, 0) ** p` for `k in {5, 15, 31, 51}` and `p in {1, 2, 4, 8}`
- **Cutoff targets:** False alarm rate `<= 10.00%` (non-abusive marked `Likely hurtful`), Missed abuse rate `<= 10.00%` (abusive marked `No match`), minimizing `Unclear rate`.

### Metric Definitions
- **Precision (abusive):** `TP / (TP + FP)` among rows predicted `Likely hurtful` (`score >= high`).
- **Recall (abusive):** `TP / all_abusive` (fraction of abusive rows predicted `Likely hurtful`).
- **False alarm rate (FAR):** fraction of non-abusive rows predicted `Likely hurtful` (`score >= high`).
- **Missed abuse rate (MAR):** fraction of abusive rows predicted `No match` (`score < low`).
- **Unclear rate:** fraction of all rows with `low <= score < high`.

## Current App Baseline (`k=15, p=1`, `low=0.40, high=0.55` from `config.json`)

| Scope | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 80.44% | 79.60% | 19.36% | 9.26% | 13.29% |
| Hindi | 83.76% | 75.30% | 14.60% | 12.60% | 13.15% |
| Tamil | 79.92% | 84.00% | 21.10% | 7.20% | 11.75% |
| Telugu | 81.32% | 82.70% | 19.00% | 8.40% | 12.10% |
| Malayalam | 80.69% | 72.30% | 17.30% | 10.90% | 16.25% |
| Kannada | 77.14% | 83.70% | 24.80% | 7.20% | 13.20% |

## All 16 `(k, p)` Settings With Target-Calibrated Cut-Offs (`FAR <= 10%`, `MAR <= 10%`)

| k | p | Low | High | Targets Met | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate | Note |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 5 | 1 | 0.3973 | 0.7984 | Yes | 86.03% | 61.60% | 10.00% | 9.98% | 27.27% |  |
| 5 | 2 | 0.3946 | 0.7969 | Yes | 86.08% | 61.58% | 9.96% | 10.00% | 27.29% |  |
| 5 | 4 | 0.3889 | 0.7937 | Yes | 86.08% | 61.60% | 9.96% | 10.00% | 27.31% |  |
| 5 | 8 | 0.3782 | 0.7873 | Yes | 86.06% | 61.72% | 10.00% | 10.00% | 27.17% |  |
| 15 | 1 | 0.4015 | 0.6688 | Yes | 86.73% | 65.34% | 10.00% | 10.00% | 23.89% | Baseline (k=15, p=1) |
| 15 | 2 | 0.4030 | 0.6710 | Yes | 86.73% | 65.34% | 10.00% | 10.00% | 23.90% |  |
| 15 | 4 | 0.4063 | 0.6755 | Yes | 86.73% | 65.36% | 10.00% | 9.98% | 23.88% |  |
| 15 | 8 | 0.4142 | 0.6841 | Yes | 86.74% | 65.42% | 10.00% | 10.00% | 23.63% |  |
| 31 | 1 | 0.4496 | 0.6775 | Yes | 86.90% | 66.22% | 9.98% | 10.00% | 23.74% |  |
| 31 | 2 | 0.4476 | 0.6776 | Yes | 86.95% | 66.22% | 9.94% | 10.00% | 23.74% |  |
| 31 | 4 | 0.4447 | 0.6778 | Yes | 86.91% | 66.26% | 9.98% | 10.00% | 23.62% |  |
| 31 | 8 | 0.4420 | 0.6783 | Yes | 86.91% | 66.38% | 10.00% | 10.00% | 23.30% |  |
| 51 | 1 | 0.4515 | 0.6835 | Yes | 86.67% | 64.88% | 9.98% | 10.00% | 24.23% |  |
| 51 | 2 | 0.4520 | 0.6805 | Yes | 86.67% | 64.90% | 9.98% | 10.00% | 24.23% |  |
| 51 | 4 | 0.4527 | 0.6743 | Yes | 86.75% | 65.48% | 10.00% | 9.96% | 23.92% |  |
| 51 | 8 | 0.4550 | 0.6746 | Yes | 86.86% | 66.12% | 10.00% | 10.00% | 23.32% |  |

## Best Three Settings (Lowest Unclear Rate Meeting Targets)

| Rank | k | p | Low | High | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #1 | 31 | 8 | 0.4420 | 0.6783 | 86.91% | 66.38% | 10.00% | 10.00% | 23.30% |
| #2 | 51 | 8 | 0.4550 | 0.6746 | 86.86% | 66.12% | 10.00% | 10.00% | 23.32% |
| #3 | 31 | 4 | 0.4447 | 0.6778 | 86.91% | 66.26% | 9.98% | 10.00% | 23.62% |

## Per-Language Results Across All 16 Settings

### `k=5, p=1` (`low=0.3973`, `high=0.7984`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 87.62% | 56.60% | 8.00% | 12.00% | 27.05% |
| Tamil | 83.90% | 64.60% | 12.40% | 8.30% | 25.90% |
| Telugu | 88.56% | 68.10% | 8.80% | 9.10% | 23.90% |
| Malayalam | 86.52% | 52.00% | 8.10% | 12.50% | 31.05% |
| Kannada | 84.01% | 66.70% | 12.70% | 8.00% | 28.45% |

### `k=5, p=2` (`low=0.3946`, `high=0.7969`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 87.62% | 56.60% | 8.00% | 12.10% | 27.00% |
| Tamil | 83.90% | 64.60% | 12.40% | 8.30% | 25.90% |
| Telugu | 88.56% | 68.10% | 8.80% | 9.10% | 23.90% |
| Malayalam | 86.64% | 51.90% | 8.00% | 12.50% | 31.15% |
| Kannada | 84.11% | 66.70% | 12.60% | 8.00% | 28.50% |

### `k=5, p=4` (`low=0.3889`, `high=0.7937`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 87.62% | 56.60% | 8.00% | 12.10% | 27.05% |
| Tamil | 83.90% | 64.60% | 12.40% | 8.30% | 25.95% |
| Telugu | 88.56% | 68.10% | 8.80% | 9.10% | 23.95% |
| Malayalam | 86.67% | 52.00% | 8.00% | 12.50% | 31.10% |
| Kannada | 84.11% | 66.70% | 12.60% | 8.00% | 28.50% |

### `k=5, p=8` (`low=0.3782`, `high=0.7873`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 87.64% | 56.70% | 8.00% | 12.00% | 27.00% |
| Tamil | 83.90% | 64.60% | 12.40% | 8.50% | 25.75% |
| Telugu | 88.47% | 68.30% | 8.90% | 9.10% | 23.75% |
| Malayalam | 86.71% | 52.20% | 8.00% | 12.50% | 31.00% |
| Kannada | 84.03% | 66.80% | 12.70% | 7.90% | 28.35% |

### `k=15, p=1` (`low=0.4015`, `high=0.6688` — Baseline)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 88.92% | 59.40% | 7.40% | 13.50% | 23.75% |
| Tamil | 84.98% | 70.70% | 12.50% | 7.80% | 21.55% |
| Telugu | 88.49% | 70.70% | 9.20% | 9.00% | 21.50% |
| Malayalam | 88.10% | 54.80% | 7.40% | 11.50% | 28.90% |
| Kannada | 84.04% | 71.10% | 13.50% | 8.20% | 23.75% |

### `k=15, p=2` (`low=0.4030`, `high=0.6710`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 88.92% | 59.40% | 7.40% | 13.50% | 23.75% |
| Tamil | 84.98% | 70.70% | 12.50% | 7.80% | 21.55% |
| Telugu | 88.49% | 70.70% | 9.20% | 9.00% | 21.55% |
| Malayalam | 88.10% | 54.80% | 7.40% | 11.50% | 28.90% |
| Kannada | 84.04% | 71.10% | 13.50% | 8.20% | 23.75% |

### `k=15, p=4` (`low=0.4063`, `high=0.6755`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 88.92% | 59.40% | 7.40% | 13.40% | 23.75% |
| Tamil | 84.98% | 70.70% | 12.50% | 7.80% | 21.55% |
| Telugu | 88.49% | 70.70% | 9.20% | 9.00% | 21.50% |
| Malayalam | 88.12% | 54.90% | 7.40% | 11.50% | 28.85% |
| Kannada | 84.04% | 71.10% | 13.50% | 8.20% | 23.75% |

### `k=15, p=8` (`low=0.4142`, `high=0.6841`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 89.10% | 59.70% | 7.30% | 13.40% | 23.50% |
| Tamil | 84.86% | 70.60% | 12.60% | 7.80% | 21.35% |
| Telugu | 88.69% | 70.60% | 9.00% | 9.10% | 21.45% |
| Malayalam | 87.90% | 55.20% | 7.60% | 11.50% | 28.45% |
| Kannada | 84.02% | 71.00% | 13.50% | 8.20% | 23.40% |

### `k=31, p=1` (`low=0.4496`, `high=0.6775`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 88.69% | 60.40% | 7.70% | 13.60% | 22.90% |
| Tamil | 85.19% | 71.30% | 12.40% | 7.10% | 22.05% |
| Telugu | 90.15% | 72.30% | 7.90% | 8.70% | 22.05% |
| Malayalam | 86.72% | 54.20% | 8.30% | 12.10% | 27.65% |
| Kannada | 84.28% | 72.90% | 13.60% | 8.50% | 24.05% |

### `k=31, p=2` (`low=0.4476`, `high=0.6776`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 88.69% | 60.40% | 7.70% | 13.60% | 22.85% |
| Tamil | 85.29% | 71.30% | 12.30% | 7.10% | 22.10% |
| Telugu | 90.15% | 72.30% | 7.90% | 8.70% | 22.05% |
| Malayalam | 86.86% | 54.20% | 8.20% | 12.10% | 27.65% |
| Kannada | 84.28% | 72.90% | 13.60% | 8.50% | 24.05% |

### `k=31, p=4` (`low=0.4447`, `high=0.6778`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 88.74% | 60.70% | 7.70% | 13.50% | 22.70% |
| Tamil | 85.19% | 71.30% | 12.40% | 7.30% | 21.85% |
| Telugu | 90.14% | 72.20% | 7.90% | 8.70% | 21.90% |
| Malayalam | 86.86% | 54.20% | 8.20% | 12.00% | 27.65% |
| Kannada | 84.18% | 72.90% | 13.70% | 8.50% | 24.00% |

### `k=31, p=8` (`low=0.4420`, `high=0.6783`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 88.78% | 60.90% | 7.70% | 13.50% | 22.25% |
| Tamil | 85.07% | 71.20% | 12.50% | 7.30% | 21.70% |
| Telugu | 90.29% | 72.50% | 7.80% | 8.70% | 21.60% |
| Malayalam | 86.78% | 54.50% | 8.30% | 12.10% | 27.25% |
| Kannada | 84.16% | 72.80% | 13.70% | 8.40% | 23.70% |

### `k=51, p=1` (`low=0.4515`, `high=0.6835`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 87.88% | 58.00% | 8.00% | 13.50% | 23.85% |
| Tamil | 85.21% | 70.30% | 12.20% | 7.80% | 22.35% |
| Telugu | 88.72% | 70.80% | 9.00% | 8.50% | 21.70% |
| Malayalam | 86.84% | 52.80% | 8.00% | 11.60% | 28.75% |
| Kannada | 85.09% | 72.50% | 12.70% | 8.60% | 24.50% |

### `k=51, p=2` (`low=0.4520`, `high=0.6805`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 87.88% | 58.00% | 8.00% | 13.50% | 23.85% |
| Tamil | 85.21% | 70.30% | 12.20% | 7.80% | 22.35% |
| Telugu | 88.72% | 70.80% | 9.00% | 8.50% | 21.70% |
| Malayalam | 86.86% | 52.90% | 8.00% | 11.70% | 28.65% |
| Kannada | 85.09% | 72.50% | 12.70% | 8.50% | 24.60% |

### `k=51, p=4` (`low=0.4527`, `high=0.6743`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 88.04% | 58.90% | 8.00% | 13.50% | 23.25% |
| Tamil | 85.14% | 70.50% | 12.30% | 7.80% | 22.20% |
| Telugu | 88.72% | 70.80% | 9.00% | 8.50% | 21.75% |
| Malayalam | 87.16% | 54.30% | 8.00% | 11.50% | 28.05% |
| Kannada | 85.16% | 72.90% | 12.70% | 8.50% | 24.35% |

### `k=51, p=8` (`low=0.4550`, `high=0.6746`)

| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 88.48% | 59.90% | 7.80% | 13.40% | 22.60% |
| Tamil | 84.98% | 70.70% | 12.50% | 8.00% | 21.65% |
| Telugu | 89.07% | 71.70% | 8.80% | 8.50% | 21.20% |
| Malayalam | 87.42% | 54.90% | 7.90% | 11.60% | 27.50% |
| Kannada | 84.95% | 73.40% | 13.00% | 8.50% | 23.65% |
