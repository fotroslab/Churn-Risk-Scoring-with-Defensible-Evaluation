# Data card

## Snapshot

Fictional telecom customer snapshot published by IBM: 7,043 customers, one row
per customer, 19 service/account features, binary churn label. Cross-sectional:
no snapshot date, no time series, no label window. Treated as a static
benchmark throughout this project.

## Provenance

| Item | Value |
| --- | --- |
| Source | IBM `telco-customer-churn-on-icp4d`, `data/Telco-Customer-Churn.csv` |
| Download URL | https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv |
| Repository | https://github.com/IBM/telco-customer-churn-on-icp4d |
| License | Apache License 2.0 |
| Pinned commit | d5371f5d83a446ad5673cbcca3b814b926491f8a (2020-06-25) |
| File blob SHA | 3de7a612d1609f25f21a455bda77948729369002 |
| SHA-256 of download | 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91 |
| Retrieved | 2026-11-27 |
| Size | 970,457 bytes |

## Grain and label

| Item | Value |
| --- | --- |
| Rows / customers | 7,043 / 7,043 (ids unique, zero duplicates) |
| Label `Churn` | Yes = 1,869 (26.54%), No = 5,174 |
| Id | `customerID`, opaque vendor key, never a feature |
| Time fields | None |
| Post-churn columns | None present (verified: no cancellation reason, no post-churn status) |

## Columns

| Column | Role | Type | Notes |
| --- | --- | --- | --- |
| customerID | id | string | opaque key |
| gender | feature | categorical | Female, Male |
| SeniorCitizen | feature | numeric 0/1 | treated as numeric |
| Partner | feature | Yes/No | |
| Dependents | feature | Yes/No | |
| tenure | feature | int 0-72 | months with provider |
| PhoneService | feature | Yes/No | |
| MultipleLines | feature | Yes/No/No phone service | |
| InternetService | feature | DSL/Fiber optic/No | |
| OnlineSecurity | feature | Yes/No/No internet service | |
| OnlineBackup | feature | Yes/No/No internet service | |
| DeviceProtection | feature | Yes/No/No internet service | |
| TechSupport | feature | Yes/No/No internet service | |
| StreamingTV | feature | Yes/No/No internet service | |
| StreamingMovies | feature | Yes/No/No internet service | |
| Contract | feature | Month-to-month/One year/Two year | |
| PaperlessBilling | feature | Yes/No | |
| PaymentMethod | feature | 4 levels | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) |
| MonthlyCharges | feature | float 18.25-118.75 | currency units as published, unlabeled |
| TotalCharges | feature | float 18.8-8684.8 + 11 blanks | blanks = tenure 0, coerced to NaN, median-imputed inside the pipeline |
| Churn | label | Yes/No | mapped to 1/0, strict (unknown values rejected) |

## Quality audit (real run)

- Duplicate ids: 0. Negative tenure/charges: 0.
- Missing after coercion: only `TotalCharges`, 11 values, all tenure 0. Nothing
  else missing.
- `TotalCharges` stored as text in the vendor file (hence the object dtype);
  blanks are legitimate "nothing billed yet" cases, not corruption.
- Categorical levels include explicit "No internet service" / "No phone service"
  values; kept as informative levels, not treated as missing.
- Class balance 26.5% churn: imbalanced enough that PR-AUC and Brier lead the
  evaluation, not accuracy.

## Known limits

- No dates: tenure/contract/charges describe the account at snapshot time under
  the documented assumption that all features predate the label cutoff.
- No geography, usage, support tickets, or price history beyond the 19 columns.
- Fictional vendor data: useful for method demonstration, not for claims about
  any real customer base.
