# Final Test Split Evaluation (`dataset_80_10_10/*_test.csv`)

## Configuration
- **Embedding mode:** `api` (Param 2 Embedding)
- **Reference corpus:** `92,660` rows (`9,266` per label per language)
- **Phrase bank:** `16` entries (`phrase_bank_verdict_similarity=0.85`)
- **Neighbor vote:** `top_k=31`, `similarity_power=8`, `low=0.442`, `high=0.6783`, `min_neighbor_similarity=0.15`
- **Test split size:** `15,243` rows (`pb_escalations=1`)

## Overall & Per-Language Test Results

| Scope | n_test | Precision | Recall | F1 | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 15243 | 86.92% | 66.68% | 75.46% | 9.86% | 9.90% | 23.40% |
| Hindi | 3364 | 88.96% | 59.85% | 71.56% | 8.06% | 12.79% | 23.60% |
| Tamil | 3000 | 83.80% | 69.72% | 76.11% | 11.95% | 9.36% | 20.90% |
| Telugu | 3000 | 91.33% | 72.70% | 80.95% | 7.52% | 8.63% | 20.03% |
| Malayalam | 2585 | 85.84% | 56.43% | 68.10% | 7.84% | 9.98% | 28.67% |
| Kannada | 3294 | 84.54% | 72.95% | 78.32% | 13.37% | 8.43% | 24.41% |
