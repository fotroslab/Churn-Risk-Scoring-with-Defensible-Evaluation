"""Churn risk review app (R03, static benchmark).

Analyst-facing review of precomputed scores, evaluation, and errors.
Loads artifacts only; training happens in scripts/train_evaluate.py.
"""

import json
import random
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
FIGS = ART / "figures"

st.set_page_config(page_title="Churn Risk Review (R03)", layout="wide")

CSS = """
<style>
.block-container {max-width:1440px; padding:2rem;}
.kpi-grid {display:grid; grid-template-columns:repeat(4, 1fr); gap:1rem; margin:1rem 0 1.5rem 0;}
.kpi-card {border:1px solid #E5DFD3; background:#FFFFFF; border-radius:10px;
  padding:1rem 1.25rem; min-height:118px;}
.kpi-card:hover {border-color:#9A3412;}
.kpi-card .kpi-label {font-size:0.78rem; letter-spacing:0.04em; text-transform:uppercase;
  color:#6B7280; margin:0 0 0.35rem 0;}
.kpi-card .kpi-value {font-size:1.7rem; font-weight:700; color:#1F2937; margin:0;}
.kpi-card .kpi-sub {font-size:0.85rem; color:#6B7280; margin:0.25rem 0 0 0;}
.how-grid {display:grid; grid-template-columns:repeat(3, 1fr); gap:1rem; margin:1rem 0;}
.how-card {border:1px solid #E5DFD3; background:#FFFFFF; border-radius:10px;
  padding:1rem 1.25rem; min-height:150px;}
.how-card:hover {border-color:#9A3412;}
.how-card .how-title {font-size:1rem; font-weight:700; color:#1F2937; margin:0 0 0.4rem 0;}
.how-card .how-text {font-size:0.9rem; color:#374151; margin:0;}
@media (max-width:1100px) {
  .kpi-grid {grid-template-columns:repeat(2, 1fr);}
  .how-grid {grid-template-columns:repeat(2, 1fr);}
}
@media (max-width:600px) {
  .kpi-grid {grid-template-columns:1fr;}
  .how-grid {grid-template-columns:1fr;}
  .block-container {padding:1rem;}
}
a:focus-visible, button:focus-visible, input:focus-visible,
select:focus-visible, [tabindex]:focus-visible {
  outline:3px solid #9A3412; outline-offset:2px;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

REQUIRED = [
    "metrics.json", "audit.json", "split_manifest.json", "test_scores.csv",
    "segments_test.csv", "fp_examples.csv", "fn_examples.csv",
    "powerbi_customer_scores.csv",
    "figures/pr_curve.png", "figures/calibration.png",
    "figures/confusion_dev.png", "figures/segment_recall.png",
]


@st.cache_data
def load_json(name: str):
    with open(ART / name, encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(ART / name)


missing = [r for r in REQUIRED if not (ART / r).exists()]
if missing:
    st.error(
        "Model artifacts are missing: " + ", ".join(missing) + ". "
        "Run `python scripts/train_evaluate.py` from the project root, then reload."
    )
    st.stop()

metrics = load_json("metrics.json")
audit = load_json("audit.json")
manifest = load_json("split_manifest.json")
scores = load_csv("test_scores.csv")
segments = load_csv("segments_test.csv")
fp = load_csv("fp_examples.csv")
fn = load_csv("fn_examples.csv")

MODELS = metrics["models"]
THR = float(metrics["threshold"]["threshold"])
KAP = int(metrics["review_capacity_k"])
PREV_TEST = float(manifest["splits"]["test"]["prevalence"])

with st.sidebar:
    st.header("Review sections")
    page = st.radio(
        "Go to",
        ["Overview", "Score explorer", "Evaluation", "Error analysis", "Technical notes"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("Static benchmark: one snapshot, no time-based claims.")
    st.markdown("Built by [fotroslab](https://github.com/fotroslab)")


def page_overview() -> None:
    st.header("Churn risk scoring with defensible evaluation")
    st.write(
        "A portfolio case study that predicts which telecom customers are likely to churn, "
        "and shows exactly how far the scores can be trusted: locked label definition, "
        "leakage controls, calibrated probabilities, and published errors."
    )
    st.warning(
        "Static benchmark. The source is a single cross-sectional snapshot (7,043 customers), "
        "so this project makes no time-based or causal claims. "
        "Review capacity below is illustrative, not a real team size."
    )
    lr_te = MODELS["lr"]["test"]
    kpi = f"""
    <div class="kpi-grid" role="group" aria-label="Key figures">
      <div class="kpi-card"><p class="kpi-label">Customers scored</p>
        <p class="kpi-value">{audit['n_rows']:,}</p>
        <p class="kpi-sub">one row per customer, snapshot</p></div>
      <div class="kpi-card"><p class="kpi-label">Churn rate</p>
        <p class="kpi-value">{audit['prevalence']:.1%}</p>
        <p class="kpi-sub">{audit['label_counts']['Yes']:,} churners</p></div>
      <div class="kpi-card"><p class="kpi-label">Test PR-AUC (LR)</p>
        <p class="kpi-value">{lr_te['pr_auc']:.3f}</p>
        <p class="kpi-sub">no-skill reference: {PREV_TEST:.3f}</p></div>
      <div class="kpi-card"><p class="kpi-label">Test Brier (LR)</p>
        <p class="kpi-value">{lr_te['brier']:.3f}</p>
        <p class="kpi-sub">lower is better; prevalence: {MODELS['prevalence']['test']['brier']:.3f}</p></div>
    </div>
    """
    st.markdown(kpi, unsafe_allow_html=True)
    st.subheader("How it works")
    how = """
    <div class="how-grid" role="group" aria-label="How it works">
      <div class="how-card"><p class="how-title">1. Define the label, stop leakage</p>
        <p class="how-text">Eligible customers, pre-cutoff features, and forbidden
        post-churn columns are locked before any model runs. Splits are stratified and
        customer-disjoint.</p></div>
      <div class="how-card"><p class="how-title">2. Baselines first, then one challenger</p>
        <p class="how-text">Prevalence and majority baselines plus logistic regression set
        the bar. A single limited gradient-boosting model with development-fit
        calibration tries to beat it.</p></div>
      <div class="how-card"><p class="how-title">3. Judge by calibration and errors</p>
        <p class="how-text">Ranking (PR-AUC), probability quality (Brier, calibration),
        recall at a stated review capacity, and segment-level false positives and
        false negatives decide what to trust.</p></div>
    </div>
    """
    st.markdown(how, unsafe_allow_html=True)
    st.info("Start with Score explorer to review individual customers, "
            "then Evaluation for metrics and Error analysis for failure patterns.")


def page_explorer() -> None:
    st.header("Score explorer")
    st.write("Review predicted churn risk for individual test-set customers. "
             "Ids are the opaque vendor keys from the public snapshot.")
    ids = scores["customer_id"].tolist()
    col_sel, col_btn = st.columns([3, 1])
    with col_sel:
        sel = st.selectbox("Customer (test set)", ids, index=0)
    with col_btn:
        st.write("")
        if st.button("Show a random customer"):
            sel = random.choice(ids)
            st.session_state["random_pick"] = sel
    sel = st.session_state.get("random_pick", sel)
    row = scores.loc[scores["customer_id"] == sel].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Calibrated GBM risk", f"{row['p_gbm']:.3f}")
    m2.metric("Logistic regression risk", f"{row['p_lr']:.3f}")
    m3.metric("Prevalence reference", f"{PREV_TEST:.3f}")
    m4.metric("Flagged at threshold", "Yes" if row["flagged"] == 1 else "No")
    st.progress(float(row["p_gbm"]), text=f"Threshold {THR:.3f} (max F1 on development)")

    st.subheader("Customer snapshot (pre-cutoff features)")
    fields = ["Contract", "InternetService", "tenure", "tenure_band", "MonthlyCharges",
              "TotalCharges", "PaymentMethod", "PaperlessBilling", "SeniorCitizen",
              "Partner", "Dependents", "PhoneService", "TechSupport"]
    detail = pd.DataFrame({"Field": fields,
                           "Value": [row[c] for c in fields]})
    st.dataframe(detail, use_container_width=True, hide_index=True)

    st.subheader("Segment context (test set, calibrated GBM)")
    seg = segments[(segments["segment"] == "Contract")
                   & (segments["level"] == row["Contract"])].iloc[0]
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Segment size", f"{int(seg['n']):,}")
    s2.metric("Segment churn rate", f"{seg['prevalence']:.1%}")
    s3.metric("Segment recall", f"{seg['recall']:.2f}")
    s4.metric("Segment false-positive rate", f"{seg['fpr']:.2f}")
    st.write("Associations only: a high score means the customer resembles past churners "
             "in the snapshot. It does not explain why anyone left.")


def page_evaluation() -> None:
    st.header("Evaluation")
    st.write(f"Decision threshold {THR:.3f}, selected once on development "
             f"({metrics['threshold']['policy']}, dev F1 "
             f"{metrics['threshold']['f1']:.3f}), then frozen for test.")

    st.subheader("Ranking and probability quality")
    rows = []
    for model, label in (("prevalence", "Prevalence (no-skill)"),
                         ("majority", "Majority vote"),
                         ("lr", "Logistic regression"),
                         ("gbm_calibrated", "Calibrated GBM")):
        for split in ("development", "test"):
            m = MODELS[model][split]
            if model == "prevalence":
                rows.append([label, split, f"{m['pr_auc_no_skill']:.4f} (ref)",
                             "0.5000 (ref)", f"{m['brier']:.4f}", f"{m['log_loss']:.4f}"])
            elif model == "majority":
                rows.append([label, split, "n/a", "n/a", "n/a",
                             f"acc {m['accuracy']:.4f}"])
            else:
                rows.append([label, split, f"{m['pr_auc']:.4f}", f"{m['roc_auc']:.4f}",
                             f"{m['brier']:.4f}", f"{m['log_loss']:.4f}"])
    st.dataframe(pd.DataFrame(rows, columns=["Model", "Split", "PR-AUC", "ROC-AUC",
                                             "Brier", "Log loss / accuracy"]),
                 use_container_width=True, hide_index=True)
    st.write("Headline finding: on the untouched test set the gradient-boosting challenger "
             "did not beat logistic regression (test PR-AUC "
             f"{MODELS['gbm_calibrated']['test']['pr_auc']:.4f} vs "
             f"{MODELS['lr']['test']['pr_auc']:.4f}; Brier "
             f"{MODELS['gbm_calibrated']['test']['brier']:.4f} vs "
             f"{MODELS['lr']['test']['brier']:.4f}). The honest pick is the simpler model.")

    st.subheader("Precision-recall and calibration (test)")
    st.image(str(FIGS / "pr_curve.png"), use_container_width=True,
             caption="Precision-recall curves on the untouched test set.")
    st.image(str(FIGS / "calibration.png"), use_container_width=True,
             caption="Calibration on the untouched test set. Closer to the diagonal is better.")
    with st.expander("Calibration table (calibrated GBM, test)"):
        st.dataframe(load_csv("calibration_gbm_test.csv"), use_container_width=True,
                     hide_index=True)

    st.subheader(f"Recall at illustrative review capacity (k = {KAP})")
    cap_rows = []
    for model, label in (("lr", "Logistic regression"),
                         ("gbm_calibrated", "Calibrated GBM")):
        for split in ("development", "test"):
            r = MODELS[model][split]["recall_at_capacity"]
            cap_rows.append([label, split, r["k"], r["captured_churners"],
                             r["total_churners"], f"{r['recall']:.4f}",
                             f"{r['precision_at_k']:.4f}"])
    st.dataframe(pd.DataFrame(cap_rows, columns=["Model", "Split", "Capacity k",
                                                 "Captured churners", "Churners total",
                                                 "Recall", "Precision at k"]),
                 use_container_width=True, hide_index=True)
    st.write("Denominator is exact: captured churners out of all churners in the split. "
             "Capacity is illustrative, not a real team size.")

    st.subheader("Confusion at the frozen threshold")
    st.image(str(FIGS / "confusion_dev.png"), use_container_width=True,
             caption="Confusion matrix on development at the frozen threshold.")
    t = MODELS["gbm_calibrated"]["test"]["at_frozen_threshold"]
    st.dataframe(pd.DataFrame([["Test (same frozen threshold)", t["tn"], t["fp"],
                                t["fn"], t["tp"], f"{t['precision']:.4f}",
                                f"{t['recall']:.4f}", f"{t['f1']:.4f}"]],
                               columns=["Split", "TN", "FP", "FN", "TP",
                                        "Precision", "Recall", "F1"]),
                 use_container_width=True, hide_index=True)


def page_errors() -> None:
    st.header("Error analysis")
    st.write("Where the calibrated GBM fails on the test set at the frozen threshold. "
             "Small segments need care: few positives make recall jumpy.")
    st.subheader("Performance by segment")
    show = segments.copy()
    for c in ("prevalence", "precision", "recall", "fpr", "fnr", "brier"):
        show[c] = show[c].round(4)
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.image(str(FIGS / "segment_recall.png"), use_container_width=True,
             caption="Recall and false-positive rate by contract type (test).")
    st.write("Pattern: month-to-month fiber customers with short tenure carry most errors. "
             "The model over-flags them (contract false-positive rate 0.57) while missing "
             "almost all churners on one- and two-year contracts; the two-year segment has "
             "only 9 test churners, so its 0.00 recall is unsurprising and uncertain.")

    st.subheader("False positives: stayed, but scored high")
    st.dataframe(fp, use_container_width=True, hide_index=True)
    st.subheader("False negatives: churned, but scored low")
    st.dataframe(fn, use_container_width=True, hide_index=True)
    st.write("Every false positive above is a short-tenure, month-to-month fiber customer. "
             "False negatives cluster among long-tenure, contracted, or no-internet "
             "customers the model trusts too much.")


def page_technical() -> None:
    st.header("Technical notes")
    st.subheader("Pipeline")
    st.write(
        "- Snapshot of 7,043 customers; 19 pre-cutoff features; binary churn label.\n"
        "- Stratified 60/20/20 train/development/test split, customer-disjoint, seed 42.\n"
        "- ColumnTransformer inside each pipeline: median/most-frequent imputation fit "
        "on train only, scaling, one-hot with unknown-level tolerance.\n"
        "- Logistic regression baseline; one limited gradient-boosting challenger "
        "(150 trees, 31 leaves max) with sigmoid calibration on development.\n"
        "- Threshold by max F1 on development; test reported once, untouched."
    )
    st.subheader("Data provenance (summary)")
    st.write(
        "Source: IBM telco-customer-churn-on-icp4d, `data/Telco-Customer-Churn.csv`, "
        "Apache License 2.0. Pinned commit d5371f5 (2020-06-25). "
        "Full provenance, hashes, and column definitions: `data/README.md` and "
        "`docs/DATA_CARD.md`."
    )
    st.subheader("Limitations")
    st.write(
        "- Static benchmark: no snapshot date, observation window, or label maturity; "
        "no time-based or causal claims.\n"
        "- Fictional-vendor snapshot; do not treat scores as observed behavior.\n"
        "- The challenger did not beat the baseline; model choice follows the numbers.\n"
        "- Review capacity is illustrative; segment rates on tiny groups are uncertain.\n"
        "- Power BI extension ships as scored data plus DAX/build instructions only; "
        "no PBIX is fabricated."
    )
    st.subheader("Run locally")
    st.code("pip install -r requirements.txt\n"
            "python scripts/train_evaluate.py\n"
            "python scripts/smoke_test.py\n"
            "python -m streamlit run app.py", language="bash")
    st.subheader("Downloads")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Test scores (CSV)",
                       data=(ART / "test_scores.csv").read_bytes(),
                       file_name="r03_test_scores.csv", mime="text/csv")
    d2.download_button("Metrics (JSON)",
                       data=(ART / "metrics.json").read_bytes(),
                       file_name="r03_metrics.json", mime="application/json")
    d3.download_button("Power BI input (CSV)",
                       data=(ART / "powerbi_customer_scores.csv").read_bytes(),
                       file_name="r03_powerbi_customer_scores.csv", mime="text/csv")
    st.subheader("Maker")
    st.markdown("Built by [fotroslab](https://github.com/fotroslab) as a self-initiated "
                "portfolio concept. Not a client engagement.")


PAGES = {
    "Overview": page_overview,
    "Score explorer": page_explorer,
    "Evaluation": page_evaluation,
    "Error analysis": page_errors,
    "Technical notes": page_technical,
}
PAGES[page]()
