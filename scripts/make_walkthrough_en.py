"""Build the full English walkthrough PDF from executed artifacts.

Run from the project root:  python scripts/make_walkthrough_en.py
Outputs: R03_Churn_Walkthrough_EN.pdf (project root),
         artifacts/figures/before_after.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from src.artifacts import load_json
from src.config import artifacts_dir, figures_dir, project_root

ACCENT = (154, 52, 18)
INK = (31, 41, 55)
GRAY = (107, 114, 128)
LIGHT = (239, 234, 226)
WHITE = (255, 255, 255)


class WalkPDF(FPDF):
    def footer(self):
        if self.page_no() == 1:
            return
        self.set_y(-15)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*GRAY)
        self.cell(0, 10, f"R03 walkthrough - page {self.page_no()}",
                  new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")


def h2(pdf: WalkPDF, text: str) -> None:
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*ACCENT)
    pdf.cell(0, 8, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def body(pdf: WalkPDF, text: str) -> None:
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*INK)
    pdf.multi_cell(0, 5.5, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def bullets(pdf: WalkPDF, items) -> None:
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*INK)
    for item in items:
        pdf.cell(6, 5.5, "-")
        pdf.multi_cell(0, 5.5, item, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def numbered(pdf: WalkPDF, items) -> None:
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*INK)
    for i, item in enumerate(items, 1):
        pdf.cell(8, 5.5, f"{i}.")
        pdf.multi_cell(0, 5.5, item, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def table(pdf: WalkPDF, headers, rows, widths, size=9) -> None:
    pdf.set_font("Helvetica", "B", size)
    pdf.set_fill_color(*LIGHT)
    pdf.set_text_color(*INK)
    for w, h in zip(widths, headers):
        pdf.cell(w, 7, h, border=1, fill=True, align="C")
    pdf.ln()
    pdf.set_font("Helvetica", "", size)
    for row in rows:
        for w, v in zip(widths, row):
            pdf.cell(w, 7, v, border=1, align="C")
        pdf.ln()


def fig(pdf: WalkPDF, path: Path, caption: str, w: int = 170) -> None:
    if pdf.get_y() + 120 > 277:
        pdf.add_page()
    pdf.ln(2)
    x = (210 - w) / 2
    pdf.image(str(path), x=x, w=w)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*GRAY)
    pdf.cell(0, 6, caption, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.set_text_color(*INK)


def make_before_after_fig(vals: dict, path: Path) -> None:
    panels = [
        ("Ranking quality (PR-AUC)\nhigher is better",
         vals["pr_before"], vals["pr_after"], 0.70, "{:.3f}"),
        ("Probability error (Brier)\nlower is better",
         vals["brier_before"], vals["brier_after"], 0.25, "{:.3f}"),
        ("Churners found in top 300\nof 374 test churners",
         vals["cap_before"], vals["cap_after"], 400, "{:.0f}"),
        ("F1 at threshold\nhigher is better",
         vals["f1_before"], vals["f1_after"], 0.70, "{:.3f}"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.2))
    for ax, (title, before, after, xlim, fmt) in zip(axes.flat, panels):
        ax.barh(["Before (no model)", "After (model)"],
                [before, after], color=["#9CA3AF", "#9A3412"], edgecolor="black")
        for i, v in enumerate([before, after]):
            ax.text(v + xlim * 0.015, i, fmt.format(v), va="center", fontsize=10)
        ax.set_xlim(0, xlim * 1.18)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Before vs After on the untouched test set", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> Path:
    art = artifacts_dir()
    m = load_json(art / "metrics.json")
    audit = load_json(art / "audit.json")
    manifest = load_json(art / "split_manifest.json")
    figs = figures_dir()

    thr = float(m["threshold"]["threshold"])
    lr = m["models"]["lr"]["test"]
    gb = m["models"]["gbm_calibrated"]["test"]
    pv = m["models"]["prevalence"]["test"]
    splits = manifest["splits"]

    vals = {
        "pr_before": pv["pr_auc_no_skill"], "pr_after": lr["pr_auc"],
        "brier_before": pv["brier"], "brier_after": lr["brier"],
        "cap_before": 0, "cap_after": lr["recall_at_capacity"]["captured_churners"],
        "f1_before": 0.0, "f1_after": lr["at_frozen_threshold"]["f1"],
    }
    make_before_after_fig(vals, figs / "before_after.png")

    pdf = WalkPDF("P", "mm", "A4")
    pdf.set_auto_page_break(True, 20)

    # Cover.
    pdf.add_page()
    pdf.set_fill_color(*ACCENT)
    pdf.rect(0, 0, 210, 95, "F")
    pdf.set_y(18)
    pdf.set_font("Helvetica", "B", 24)
    pdf.set_text_color(*WHITE)
    pdf.multi_cell(0, 11, "Churn Risk Scoring\nwith Defensible Evaluation",
                   new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(0, 9, "Telecom portfolio case study (R03) - full walkthrough",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.set_y(105)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(*INK)
    cover = [
        f"Data: {audit['n_rows']:,} customers, {audit['label_counts']['Yes']:,} churners "
        f"({audit['prevalence']:.1%}), public IBM snapshot, Apache 2.0.",
        f"Split: train {splits['train']['n']:,} / development {splits['development']['n']:,} / "
        f"test {splits['test']['n']:,} (stratified, customer-disjoint).",
        f"Result: test PR-AUC {lr['pr_auc']:.4f}, Brier {lr['brier']:.4f}, "
        f"recall@300 {lr['recall_at_capacity']['captured_churners']}/"
        f"{lr['recall_at_capacity']['total_churners']}.",
        "Reading this PDF needs no tools. Running the project needs only Python.",
    ]
    for line in cover:
        pdf.cell(0, 8, "-  " + line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*GRAY)
    pdf.cell(0, 7, "Built by fotroslab (github.com/fotroslab). Self-initiated portfolio "
                    "concept; not a client engagement.",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")

    # 1. Problem.
    pdf.add_page()
    h2(pdf, "1. The problem")
    body(pdf, "A telecom business loses money every time a customer leaves, and "
              "keeping a customer costs less than winning a new one. Managers want "
              "to know who is likely to churn before it happens, so a limited review "
              "team can spend its time where it matters.")
    body(pdf, "The trap: most churn demos look convincing but hide the hard parts - "
              "vague labels, features that leak the future, metrics that flatter "
              "imbalanced data, and unproven claims about campaigns. This project "
              "does the unglamorous work first and reports what the scores can and "
              "cannot support.")

    # 2. Data.
    h2(pdf, "2. The data")
    body(pdf, "One public cross-sectional snapshot from IBM's telco-customer-churn "
              "project (Apache License 2.0, pinned commit d5371f5). One row per "
              "customer, 19 service and account features, binary churn label. No "
              "dates, no post-churn columns (verified), no customer identities "
              "beyond opaque vendor keys.")
    table(pdf, ("Column group", "Examples"),
          [("Account", "tenure, contract, paperless billing, payment method"),
           ("Services", "phone, internet, security, backup, support, streaming"),
           ("Charges", "monthly charges, total charges"),
           ("Label", "churn: Yes = 1, No = 0")],
          (45, 145), size=9)
    pdf.ln(2)
    bullets(pdf, [
        f"{audit['n_rows']:,} customers, {audit['label_counts']['Yes']:,} churners "
        f"({audit['prevalence']:.2%}). Imbalanced enough that accuracy would mislead.",
        "11 TotalCharges blanks, all tenure 0 (nothing billed yet). Coerced to "
        "missing and median-imputed inside the pipeline.",
        "Zero duplicate ids. Zero negative tenures or charges.",
        "Because there is no time dimension, this is a labeled static benchmark. "
        "No observation windows, no label maturity, no time-based claims.",
    ])

    # 3. Method.
    h2(pdf, "3. The method")
    numbered(pdf, [
        "Lock the label gate: eligible customers, pre-cutoff features, forbidden "
        "post-churn columns. Reject anything else before modeling.",
        f"Split stratified 60/20/20 with seed 42: train {splits['train']['n']:,}, "
        f"development {splits['development']['n']:,}, test {splits['test']['n']:,}. "
        "Customer-disjoint, verified in code.",
        "Preprocess inside each pipeline (median/most-frequent imputation fit on "
        "train only, scaling, one-hot with unknown-level tolerance).",
        "Set the bar with baselines: train prevalence, majority vote, and "
        "logistic regression (C=1.0).",
        "Challenge once: a limited gradient-boosting model (150 rounds, max 31 "
        "leaves) with sigmoid calibration fit on development only.",
        f"Pick the threshold once on development (max F1: {thr:.4f}), freeze it, "
        "and report the test set exactly once.",
    ])
    body(pdf, "Tools: Python, pandas, scikit-learn, matplotlib, Streamlit. CPU only, "
              "no GPU, no external services, no secrets.")

    # 4. Results.
    h2(pdf, "4. The results (untouched test set)")
    table(pdf, ("Model", "PR-AUC", "ROC-AUC", "Brier", "Recall@300"),
          [("Prevalence (no-skill)",
            f"{pv['pr_auc_no_skill']:.4f}", "0.5000", f"{pv['brier']:.4f}", "-"),
           ("Logistic regression",
            f"{lr['pr_auc']:.4f}", f"{lr['roc_auc']:.4f}", f"{lr['brier']:.4f}",
            f"{lr['recall_at_capacity']['captured_churners']}/"
            f"{lr['recall_at_capacity']['total_churners']}"),
           ("Calibrated GBM",
            f"{gb['pr_auc']:.4f}", f"{gb['roc_auc']:.4f}", f"{gb['brier']:.4f}",
            f"{gb['recall_at_capacity']['captured_churners']}/"
            f"{gb['recall_at_capacity']['total_churners']}")],
          (58, 28, 28, 28, 48), size=9)
    pdf.ln(2)
    t = lr["at_frozen_threshold"]
    body(pdf, f"At the frozen threshold {thr:.4f}, logistic regression reaches "
              f"precision {t['precision']:.4f}, recall {t['recall']:.4f}, F1 {t['f1']:.4f} "
              f"(TN/FP/FN/TP {t['tn']}/{t['fp']}/{t['fn']}/{t['tp']}). The headline is "
              "honest: the challenger did not beat the baseline on ranking or "
              "probability quality, so the simpler model is the recommendation.")
    fig(pdf, figs / "pr_curve.png", "Precision-recall curves on the untouched test set.")
    fig(pdf, figs / "calibration.png", "Calibration on the untouched test set: closer to "
                                       "the diagonal is better.")

    # 5. Before/After.
    h2(pdf, "5. Before vs After on the same data")
    body(pdf, "Before = no model: flag nobody (majority rule) for decisions and "
              "predict the overall churn rate (prevalence) for probabilities. "
              "After = the logistic regression model. Same test customers, same "
              "denominators.")
    table(pdf, ("Measure (test)", "Before", "After"),
          [(f"Ranking quality (PR-AUC)", f"{vals['pr_before']:.4f}", f"{vals['pr_after']:.4f}"),
           ("Probability error (Brier, lower better)", f"{vals['brier_before']:.4f}",
            f"{vals['brier_after']:.4f}"),
           ("Churners found in top 300",
            f"0/{lr['recall_at_capacity']['total_churners']}",
            f"{vals['cap_after']}/{lr['recall_at_capacity']['total_churners']}"),
           ("F1 at threshold", f"{vals['f1_before']:.4f}", f"{vals['f1_after']:.4f}")],
          (110, 40, 40), size=9)
    fig(pdf, figs / "before_after.png", "Before (no model) vs After (model), per-measure scales.")

    # 6. Errors.
    h2(pdf, "6. Where it fails (published, not hidden)")
    bullets(pdf, [
        "Month-to-month fiber customers with short tenure carry most errors: the "
        "model over-flags them (contract false-positive rate 0.57).",
        "Churners on one- and two-year contracts are mostly missed. The two-year "
        "test segment holds only 9 churners, so its 0.00 recall is honest but "
        "uncertain - a small-sample warning, not a conclusion.",
        "All 8 top false positives are short-tenure month-to-month fiber accounts. "
        "False negatives cluster among long-tenure, contracted, or no-internet "
        "customers the model trusts too much.",
    ])
    fig(pdf, figs / "segment_recall.png", "Recall and false-positive rate by contract type (test).")
    fig(pdf, figs / "confusion_dev.png", "Confusion matrix on development at the frozen threshold.")

    # 7. Limits + reproduce.
    h2(pdf, "7. Limitations")
    bullets(pdf, [
        "Static benchmark: no dates, windows, or label maturity; no temporal validity.",
        "Fictional vendor data: scores are associations, not causes and not "
        "intervention effects.",
        "Review capacity is illustrative; small-segment rates are uncertain.",
        "Never present scores as observed behavior, revenue, or audit evidence.",
    ])
    h2(pdf, "8. Reproduce everything")
    pdf.set_font("Courier", "", 9)
    pdf.set_text_color(*INK)
    pdf.multi_cell(0, 5, "pip install -r requirements.txt\n"
                         "python scripts/train_evaluate.py\n"
                         "python scripts/smoke_test.py\n"
                         "python -m streamlit run app.py",
                   new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*GRAY)
    pdf.cell(0, 6, "Built by fotroslab (github.com/fotroslab).",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    out = project_root() / "R03_Churn_Walkthrough_EN.pdf"
    pdf.output(out)
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    return out


if __name__ == "__main__":
    main()
