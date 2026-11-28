# Decision log (reversible choices, with reasons)

## D1 - Primary dataset: IBM repo CSV under Apache 2.0

Alternatives were Kaggle copies claiming CC0/CC-BY, but Kaggle downloads need
an account and their license chain is weaker. IBM's own repo offers the same
7,043-row file with a verifiable Apache-2.0 license, direct download, and a
pinnable commit. Provenance in `data/README.md`.

## D2 - Static benchmark, not temporal

The source has no dates, so observation/horizon/maturity cannot be defined.
Fabricating a temporal experiment was rejected; the honest path is a labeled
static benchmark with no time-based claims.

## D3 - Plain logistic regression baseline

No class weights: weighting would distort the probabilities the project
judges by Brier and calibration. Imbalance is handled by metric choice
(PR-AUC) instead.

## D4 - One limited GBM challenger

HistGradientBoosting, CPU-friendly, capped at 150 iterations and 31 leaves.
It did not beat LR on test; kept for comparison with the numbers shown.

## D5 - Sigmoid calibration on development via frozen base

Platt scaling suits the smooth LR-like score scale; isotonic was not needed
and would add variance on 1,409 development rows. The modern FrozenEstimator
path is used (no deprecated `cv="prefit"`).

## D6 - Threshold by max F1 on development

Documented, reproducible, and capacity-agnostic; capacity recall is reported
separately with an exact denominator instead of being folded into the
threshold.

## D7 - Illustrative capacity k = 300

Roughly one-fifth of a 1,409-row split: large enough for a stable recall
reading, small enough to mean "a review queue". Labeled illustrative
everywhere it appears.

## D8 - No SHAP, no uploader, no CRM/API

Global LR coefficients plus segment/error tables answer "why flagged" at the
needed depth without new dependencies. A CSV uploader would widen the input
attack surface for no evaluation gain. CRM/API/campaign tooling is out of
scope by design.

## D9 - Power BI as data + instructions, not a PBIX

No PBIX is fabricated on Linux without Power BI Desktop. The extension ships
scored data, DAX measures, and build steps; the PBIX itself is Pending review.
