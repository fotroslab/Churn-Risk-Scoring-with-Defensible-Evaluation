# Model card

## Intended use

Portfolio demonstration of defensible churn-risk scoring: baselines, one
limited challenger, calibration, and published errors. Assists an analyst in
reviewing risk, not an operator in running campaigns. No retention effect is
claimed or measured.

Out of scope: credit/eligibility decisions, automated outreach, causal
statements about why customers leave, and any use on real customer data without
a fresh label-gate review.

## Data and splits

- 7,043 customers, 19 pre-cutoff features, 26.54% churn (see `DATA_CARD.md`).
- Stratified 60/20/20 split, seed 42, customer-disjoint (verified, overlap
  false): train 4,225, development 1,409, test 1,409.
- Preprocessing fit on train only; calibration and threshold on development;
  test untouched until final reporting (see `SPLIT_MANIFEST.md`).

## Models

| Model | Form |
| --- | --- |
| Prevalence | constant P(churn) = train prevalence; no-skill reference |
| Majority | constant "stay"; accuracy reference only |
| Logistic regression | C=1.0, max_iter=1000, in-pipeline impute/scale/one-hot |
| Calibrated GBM | HistGradientBoosting (150 iter, lr 0.06, max 31 leaves, min 20/leaf) + sigmoid (Platt) calibration on development via frozen base |

Decision threshold 0.2720: max F1 on development (dev F1 0.6263,
precision 0.5137, recall 0.8021), frozen for test.

## Results on the untouched test set (1,409 customers, 374 churners)

| Model | PR-AUC | ROC-AUC | Brier | Log loss |
| --- | --- | --- | --- | --- |
| Prevalence (ref) | 0.2654 | 0.5000 | 0.1950 | 0.5787 |
| Logistic regression | 0.6338 | 0.8428 | 0.1378 | 0.4198 |
| Calibrated GBM | 0.6281 | 0.8329 | 0.1408 | 0.4293 |

At the frozen threshold (test): LR precision 0.5141, recall 0.7781, F1 0.6191
(TN/FP/FN/TP 760/275/83/291); GBM precision 0.5089, recall 0.7674, F1 0.6119
(758/277/87/287).

Recall at illustrative capacity k=300 (test): LR 198/374 = 0.5294
(precision@k 0.66); GBM 189/374 = 0.5053 (precision@k 0.63).

Headline: the challenger did not beat the baseline on test ranking or
probability quality. The defensible pick is logistic regression; the GBM stays
in the report for comparison, not as the recommended model.

## Error behavior

- Over-flags short-tenure month-to-month fiber customers (contract FPR 0.57).
- Misses almost all churners on one- and two-year contracts; the two-year test
  segment holds only 9 churners, so its 0.00 recall is uncertain, not conclusive.
- All 8 top false positives are month-to-month fiber accounts under 12 months;
  false negatives cluster among long-tenure, contracted, or no-internet
  customers. Full tables: `artifacts/segments_test.csv`, `fp_examples.csv`,
  `fn_examples.csv`.

## Limitations and risks

- Static benchmark: no temporal validity, no observation/prediction windows.
- Scores are associations with past churn patterns, not causes and not
  intervention effects.
- Review capacity is illustrative; segment rates on tiny groups are noisy.
- Fictional snapshot: do not present scores as observed behavior, revenue
  impact, or audit-ready evidence.

## Reproducibility

`python scripts/train_evaluate.py` from the project root regenerates every
number above. Versions: Python 3.13.18, scikit-learn 1.6.1, pandas 2.2.3,
numpy 2.3.5. Full lock: `requirements-lock.txt`.
