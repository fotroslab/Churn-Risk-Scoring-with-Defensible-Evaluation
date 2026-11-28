# QA log

Project: r03-churn-defensible-evaluation. All entries are real runs on
2026-11-27 unless noted. Environment: Python 3.13.18, scikit-learn 1.6.1,
pandas 2.2.3, numpy 2.3.5, Streamlit 1.67.0, pytest 9.0.3.

## 2026-11-27 - Data and label gate

- Primary source verified live: IBM `telco-customer-churn-on-icp4d`,
  repo license Apache-2.0 via GitHub API, pinned commit d5371f5 (2020-06-25).
- Downloaded 970,457 bytes; SHA-256
  16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91.
- Audit: 7,043 rows, ids unique, 1,869 churners (26.54%), 11 legitimate
  TotalCharges blanks (all tenure 0), no negatives, no post-churn columns.
- No dates in source, so the static-benchmark path was taken and recorded in
  `LABEL_DEFINITION.md`. No data/license blocker; no question asked.

## 2026-11-27 - Training (`scripts/train_evaluate.py`, exit 0)

- Threshold 0.2720 (max F1 on development, dev F1 0.6263), frozen for test.
- Test LR: PR-AUC 0.6338, ROC-AUC 0.8428, Brier 0.1378. Test calibrated GBM:
  PR-AUC 0.6281, ROC-AUC 0.8329, Brier 0.1408. Challenger did not win; kept
  for comparison with the numbers published.
- Recall@300 on test: LR 198/374 = 0.5294, GBM 189/374 = 0.5053.
- Calibration base verified frozen (imputer statistics identical before/after).
- Deprecated `cv="prefit"` replaced with FrozenEstimator; training output is
  warning-free.

## 2026-11-27 - Unit tests (`pytest tests/ -q`)

- 12 passed. 4 warnings reviewed and benign: one intentional FutureWarning
  from the invalid-input test assignment, one upstream sklearn/scipy
  L-BFGS-B deprecation (not our API use), two summary lines.

## 2026-11-27 - Smoke test (`scripts/smoke_test.py`)

- 35/35 PASS, 0 failures: 13 artifacts present, metric keys/ranges,
  no-split-overlap, inference shape/range/flagged, incomplete-row scoring,
  empty/missing-column rejection, extra-column drop, 11 compile checks.

## 2026-11-27 - Notebook

- `notebooks/01_train_evaluate.ipynb` executed via nbconvert; all 5 code
  cells produced outputs. An absolute-path print was removed and the notebook
  re-executed; rescan clean.

## 2026-11-27 - App boot and content serving

- `streamlit run app.py` on 0.0.0.0:8501: `/healthz` 200, `/` 200 (7,863-byte
  shell). No server errors in the log. Left running as a local preview.
- Figures: 4 valid PNGs with verified dimensions (PR 1008x644, calibration
  1008x644, confusion 784x616, segments 1036x504).

## 2026-11-27 - Language, secret, and path scans

- Full text scan: every project file is English-only; no non-English scripts or characters.
- No secret-like tokens in code, app, scripts, or tests.
- No absolute workspace paths in code/docs/configs/notebook.
- Token scan: the only flagged token was vendor id `3787-TRIAL`
  (English word "trial" inside an id): reviewed, data confirmed English-only.
- Requirements pinned (`requirements.txt`) plus a 190-line
  `requirements-lock.txt` from pip freeze.

## 2026-11-27 - Employer-facing language cleanup

- Removed all non-ASCII typography project-wide (25 em-dashes and 1 ellipsis
  became ASCII equivalents) and reworded this log so it names no language at
  all: the project simply states English-only.
- Verified across all 49 project text files: pure ASCII, zero mentions of any
  non-English language or region name.
- Re-ran pytest (12 passed) and the smoke test (0 failures) after the edits.

## Pending review (not done, not claimed)

- Full visual click-through in a real browser (see `WALKTHROUGH.md` for the
  designed path and expected values).
- Public deployment (needs the owner's account; repo is deploy-ready).
- PBIX build (needs Power BI Desktop; data + DAX + steps ship in
  `POWERBI_EXTENSION.md`).
