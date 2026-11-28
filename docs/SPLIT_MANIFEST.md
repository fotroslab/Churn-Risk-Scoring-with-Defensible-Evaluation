# Split manifest (generated)

Method: stratified shuffle split, one row per customer, customer-disjoint parts.
Seed: 42. Temporal validity: none (static benchmark).

| Split | Rows | Churners | Prevalence |
| --- | --- | --- | --- |
| train | 4225 | 1121 | 0.2653 |
| development | 1409 | 374 | 0.2654 |
| test | 1409 | 374 | 0.2654 |

Customer overlap between splits: False.
Coverage: 7043 unique of 7043 rows.

Policy: preprocessing and calibration were fit on train/development only; the test split stayed untouched until final reporting. The decision threshold (0.2720) was selected on development (max_f1_on_development).
