# Churn Risk Scoring with Defensible Evaluation (R03)

Self-initiated portfolio concept / planned demo; not a client engagement.

Telecom churn-risk scoring that shows how far its own scores can be trusted:
a locked label definition, leakage controls, baselines before any challenger,
calibrated probabilities, recall at a stated review capacity, and published
segment-level errors. Built from a public 7,043-customer snapshot.

## What this is

- Problem: spot likely churners before they leave, without fooling yourself
  about what the scores mean.
- Method: stratified customer-disjoint splits, in-pipeline preprocessing fit
  on train only, logistic-regression baseline vs one limited calibrated
  gradient-boosting challenger.
- Honest headline: on the untouched test set the challenger did not beat the
  baseline (test PR-AUC 0.6281 vs 0.6338; Brier 0.1408 vs 0.1378), so the
  simpler model is the defensible pick. The numbers stay in the report.
- Static benchmark: the source has no dates, so no time-based or causal
  claims are made anywhere.

## Results (untouched test set: 1,409 customers, 374 churners)

| Model | PR-AUC | ROC-AUC | Brier | Recall@300 |
| --- | --- | --- | --- | --- |
| Prevalence (no-skill) | 0.2654 | 0.5000 | 0.1950 | - |
| Logistic regression | 0.6338 | 0.8428 | 0.1378 | 198/374 = 0.5294 |
| Calibrated GBM | 0.6281 | 0.8329 | 0.1408 | 189/374 = 0.5053 |

Threshold 0.2720 (max F1 on development, then frozen). Review capacity is
illustrative, not a real team size. Full numbers: `docs/MODEL_REPORT.md`,
`docs/BASELINE_REPORT.md`.

## Quickstart

```bash
pip install -r requirements.txt
python scripts/train_evaluate.py   # rebuilds every artifact and report
python scripts/smoke_test.py       # 30+ checks: artifacts, inference, schema
python -m pytest tests/ -q         # leakage/split/schema unit tests
python -m streamlit run app.py     # analyst review app
```

Interactive runner: `notebooks/01_train_evaluate.ipynb`.

## Project layout

```text
app.py                  Streamlit review app (Overview, Scores, Evaluation, Errors, Notes)
src/                    config, schema, data, splits, models, evaluation, inference
scripts/                train_evaluate.py, smoke_test.py
notebooks/              thin reproducibility runner
data/raw/               vendored IBM CSV (Apache 2.0, hashed, pinned commit)
data/processed/         regenerated 60/20/20 splits
artifacts/              bundle, metrics, scores, segments, FP/FN, figures, PBIX input
tests/                  leakage, split, schema, and inference tests (seeded doubles)
docs/                   data/model cards, label gate, reports, QA log, walkthrough
```

## Data provenance (summary)

IBM `telco-customer-churn-on-icp4d`, `data/Telco-Customer-Churn.csv`,
Apache License 2.0, pinned commit d5371f5 (2020-06-25), SHA-256
`16320c9c...5e91`. Full table: `data/README.md`, `docs/DATA_CARD.md`.

## Limitations

- Static snapshot: no dates, windows, or label maturity; no temporal validity.
- Fictional vendor data: scores are associations, not causes or intervention
  effects; never present them as observed behavior, revenue, or audit evidence.
- Power BI extension ships as scored data + DAX + build steps; the PBIX build
  is Pending review (needs Power BI Desktop).

## Deploy

See `DEPLOYMENT.md`. Local preview, public deployment, and custom domain are
three different states; only local preview is verified in this repo.

## Maker

Built by [fotroslab](https://github.com/fotroslab).
