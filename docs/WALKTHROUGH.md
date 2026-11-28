# Walkthrough (designed path + expected values)

Server boot and HTTP serving verified (`/healthz` 200, `/` 200). Full visual
pass in a real browser is Pending review; every value below comes from the
executed artifacts, so a reviewer can confirm each screen in under 5 minutes.

## 1. Overview

Sidebar > Overview. Expect: title, one-paragraph intro, static-benchmark
warning, then 4 KPI cards: 7,043 customers / 26.5% churn (1,869) / test
PR-AUC 0.634 (LR) / test Brier 0.138 (LR). Below, 3 "How it works" cards
(label+leakage, baselines+challenger, calibration+errors) and a pointer to
the explorer.

## 2. Score explorer

Sidebar > Score explorer. Default selection is test customer `4376-KFVRS`
(Two year, Fiber optic, tenure 72): GBM risk 0.050, LR risk 0.039,
prevalence reference 0.265, flagged No. Progress bar sits below the 0.2720
threshold; feature table lists 13 snapshot fields; segment context shows the
Two-year contract group (n=336, churn 2.7%, recall 0.00, FPR 0.01).
"Show a random customer" picks another test id and refreshes all panels.

## 3. Evaluation

Sidebar > Evaluation. Expect: threshold line (0.2720, max F1 on development),
4-model x 2-split metric table, the headline that the challenger did not beat
LR, PR and calibration figures, an expandable calibration table, the
recall-at-300 table (LR 198/374, GBM 189/374 on test), the development
confusion figure (751/284/74/300), and the same-threshold test row
(758/277/87/287).

## 4. Error analysis

Sidebar > Error analysis. Expect: 13-row segment table (Contract,
InternetService, tenure band, seniority), the contract recall/FPR figure, 8
false positives (all short-tenure month-to-month fiber), and 8 false
negatives (long-tenure/contracted/no-internet), each with the pattern note.

## 5. Technical notes

Sidebar > Technical notes. Expect: pipeline bullets, provenance summary
(IBM, Apache 2.0, commit d5371f5), limitations, a 4-line local-run block,
three working downloads (test scores CSV, metrics JSON, Power BI input CSV),
and the maker line with the fotroslab link.

## Failure mode

If artifacts are missing, the app shows one clear error naming the missing
files and the rebuild command, instead of a traceback.
