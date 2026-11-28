# Label definition gate (record of decision)

Date: 2026-11-27. Status: decided, static-benchmark path.

## Eligible customer

Every row of the vendor file: a fictional telecom customer account with a
unique `customerID` and a recorded `Churn` value (Yes/No). Population 7,043.
No rows excluded; no hidden eligibility filter.

## Time semantics

| Item | Value |
| --- | --- |
| snapshot_date | Not present in source |
| Observation window | Not definable (no dates) |
| Prediction horizon | Not definable (no dates) |
| Label maturity | Not definable (no dates) |
| label_window_end | Not applicable |

Because no time dimension exists, the temporal path (cutoff, grouping,
purging) cannot run. Per the project prompt, no temporal experiment is
fabricated from this snapshot.

## Decision: static benchmark

- One row per customer; stratified 60/20/20 shuffle split, seed 42.
- Row splits equal customer splits; disjointness asserted in code and recorded
  in `SPLIT_MANIFEST.md` (overlap: false).
- All metrics are within-snapshot generalization only. The UI, README, and
  reports repeat this limit; "temporal validity: none" is stored in
  `artifacts/metrics.json`.

## Locked schema

- Id: `customer_id` (opaque, never a feature).
- Features: the other 19 vendor columns, assumed known at scoring time.
- Label: `churn_label` = 1 for Yes, 0 for No; unknown tokens rejected.
- Forbidden as features: cancellation reason, post-churn status, any future or
  post-churn column. Verified absent from the source; guarded in code
  (`src/schema.py`) and covered by tests.

## What would reopen this gate

A timestamped source with defined observation windows and matured labels would
allow the temporal path. Until then, any time-based claim about this project
is out of bounds.
