# Case study: churn risk scoring with defensible evaluation

## Problem

Retention teams want to know who might churn before it happens, but most churn
demos hide the hard parts: vague labels, leakage, metrics that flatter
imbalanced data, and unproven claims about campaigns. This case study does the
unglamorous work first and reports what the scores can and cannot support.

## Data

A public 7,043-customer telecom snapshot (IBM, Apache 2.0): 19 account and
service features, 26.54% churn, one row per customer, no dates, no post-churn
columns. Because there is no time dimension, the project is an explicitly
labeled static benchmark with no temporal claims.

## Method

Stratified 60/20/20 customer-disjoint splits (seed 42). Preprocessing inside
each pipeline, fit on train only. Prevalence and majority baselines plus a
logistic-regression reference, then one limited gradient-boosting challenger
with development-fit sigmoid calibration. Threshold by max F1 on development,
frozen for a single test report.

## Findings

- Test PR-AUC 0.6338 (LR) vs 0.6281 (GBM); Brier 0.1378 vs 0.1408. The
  challenger did not win, so the simpler model is the recommendation.
- At an illustrative review capacity of 300, LR captures 198 of 374 test
  churners (recall 0.53, precision@k 0.66).
- Errors concentrate where the business would expect: short-tenure
  month-to-month fiber accounts are over-flagged (FPR 0.57), while churners
  on long contracts are mostly missed - including a 9-churner two-year
  segment where 0.00 recall is honest but uncertain.
- Every claim links to an artifact: metrics JSON, segment tables, FP/FN
  examples, calibration curves, and a split manifest.

## Limits

No dates, no causality, no retention-effect measurement, fictional vendor
data. Review capacity is illustrative. The Power BI extension ships as data
plus DAX and build steps; no PBIX is fabricated.

## Takeaway

A churn model is only as good as its evaluation discipline. This project
shows the full discipline - label gate, leakage tests, baselines,
calibration, capacity recall with exact denominators, and published
failures - on a small, fully reproducible build.
