# Model report (generated)

Candidate: Logistic Regression baseline vs one limited gradient-boosting
model with Platt (sigmoid) calibration fit on development. The test split
was untouched until final reporting.

Frozen threshold: 0.2720 (max_f1_on_development, dev F1=0.6263).
Calibration base kept frozen: True.

## lr

### development

- PR-AUC: 0.6423
- ROC-AUC: 0.8360
- Brier: 0.1381
- Log loss: 0.4286
- At frozen threshold 0.2720: precision=0.5116, recall=0.7647, F1=0.6131, TN/FP/FN/TP=762/273/88/286
- Recall at illustrative capacity k=300: 198/374 churners (recall=0.5294, precision@k=0.6600)

### test

- PR-AUC: 0.6338
- ROC-AUC: 0.8428
- Brier: 0.1378
- Log loss: 0.4198
- At frozen threshold 0.2720: precision=0.5141, recall=0.7781, F1=0.6191, TN/FP/FN/TP=760/275/83/291
- Recall at illustrative capacity k=300: 198/374 churners (recall=0.5294, precision@k=0.6600)

## gbm_calibrated

### development

- PR-AUC: 0.6281
- ROC-AUC: 0.8317
- Brier: 0.1404
- Log loss: 0.4310
- At frozen threshold 0.2720: precision=0.5137, recall=0.8021, F1=0.6263, TN/FP/FN/TP=751/284/74/300
- Recall at illustrative capacity k=300: 189/374 churners (recall=0.5053, precision@k=0.6300)

### test

- PR-AUC: 0.6281
- ROC-AUC: 0.8329
- Brier: 0.1408
- Log loss: 0.4293
- At frozen threshold 0.2720: precision=0.5089, recall=0.7674, F1=0.6119, TN/FP/FN/TP=758/277/87/287
- Recall at illustrative capacity k=300: 189/374 churners (recall=0.5053, precision@k=0.6300)

## Segment error summary (test, calibrated GBM, frozen threshold)

Full table: `artifacts/segments_test.csv`. FP/FN examples: `artifacts/fp_examples.csv`, `artifacts/fn_examples.csv`.

| Segment | Level | n | Prevalence | Recall | FPR | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| Contract | Month-to-month | 773 | 0.4256 | 0.8602 | 0.5676 | 0.2056 |
| Contract | One year | 300 | 0.1200 | 0.1111 | 0.0833 | 0.1009 |
| Contract | Two year | 336 | 0.0268 | 0.0000 | 0.0092 | 0.0271 |
| InternetService | DSL | 484 | 0.2004 | 0.6598 | 0.1783 | 0.1219 |
| InternetService | Fiber optic | 613 | 0.4111 | 0.8413 | 0.5208 | 0.1956 |
| InternetService | No | 312 | 0.0801 | 0.4400 | 0.0697 | 0.0625 |
| tenure_band | 0-12 | 449 | 0.4788 | 0.8791 | 0.5641 | 0.2014 |
| tenure_band | 13-24 | 206 | 0.2913 | 0.8000 | 0.4110 | 0.1664 |
| tenure_band | 25-48 | 304 | 0.2105 | 0.6094 | 0.2125 | 0.1426 |
| tenure_band | 49-72 | 450 | 0.0778 | 0.3143 | 0.0819 | 0.0673 |
| SeniorCitizen | No | 1187 | 0.2325 | 0.7283 | 0.2382 | 0.1315 |
| SeniorCitizen | Yes | 222 | 0.4414 | 0.8776 | 0.4839 | 0.1905 |

Model reasons are associations with predicted risk, not causes of churn
and not measures of intervention effect.
