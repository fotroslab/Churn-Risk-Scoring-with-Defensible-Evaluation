# Power BI extension (independent, optional)

Status: scored data + model plan + DAX + build steps ship with this project.
No PBIX is included: building one needs Power BI Desktop with human review,
so the PBIX itself is **Pending review** and is not claimed anywhere.

## Input

`artifacts/powerbi_customer_scores.csv` (development + test scored rows):

| Column | Meaning |
| --- | --- |
| customer_id | opaque vendor key |
| split | development / test |
| label | 1 = churned, 0 = stayed |
| p_lr | logistic regression probability |
| p_gbm | calibrated GBM probability |
| flagged | p_gbm >= 0.2720 (frozen development threshold) |
| Contract, InternetService, tenure_band, tenure, MonthlyCharges, TotalCharges | segment context |

Grain: one row per scored customer. No PII beyond the fictional vendor keys.

## Model plan (2 pages, single table + measures)

1. Import the CSV as `CustomerScores`. Mark `label` as 0/1, probabilities as
   decimals. No relationships needed.
2. Page 1 "Risk overview": KPI cards (customers, churn rate, mean p_gbm),
   bar of flagged share by Contract, bar of churn rate by tenure_band, table
   of top-300 riskiest test customers.
3. Page 2 "Calibration and errors": scatter of binned mean predicted vs
   actual churn rate (use the bin table below or the app's calibration CSV),
   confusion counts at the frozen threshold, segment recall/FPR table.

## DAX measures (paste into `CustomerScores`)

```dax
Customers = COUNTROWS ( CustomerScores )

Churn Rate =
DIVIDE ( SUM ( CustomerScores[label] ), [Customers] )

Mean Predicted Risk (GBM) =
AVERAGE ( CustomerScores[p_gbm] )

Flagged Share =
DIVIDE (
    CALCULATE ( COUNTROWS ( CustomerScores ), CustomerScores[flagged] = 1 ),
    [Customers]
)

Recall at Flagged =
DIVIDE (
    CALCULATE ( SUM ( CustomerScores[label] ), CustomerScores[flagged] = 1 ),
    SUM ( CustomerScores[label] )
)

Brier Score =
AVERAGEX (
    CustomerScores,
    ( CustomerScores[p_gbm] - CustomerScores[label] ) ^ 2
)
```

Filter every visual to `split = "test"` for final reporting; use
`split = "development"` only to reproduce threshold selection.

## Build steps (Power BI Desktop)

1. Get Data > Text/CSV > `powerbi_customer_scores.csv`.
2. Create the six measures above (Modeling > New measure).
3. Build pages 1-2 per the plan; set test-split filters.
4. Validate: test churn rate 26.54%, mean p_gbm near prevalence, Brier 0.1408
   on test rows. If any number differs, the import grain is wrong.
5. Sharing: this data is public and fictional, so `Publish to web` is
   permissible; never use it for real customer data.

## Limits

- No R/Python visuals required; no gateway; scheduled refresh not needed.
- The PBIX build, visual check, and publish are Pending review (need Desktop).
