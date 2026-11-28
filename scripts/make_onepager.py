"""Build the employer one-pager PDF from executed artifacts.

Run from the project root:  python scripts/make_onepager.py
Output: R03_Churn_Evaluation_OnePager.pdf (project root).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from src.artifacts import load_json
from src.config import artifacts_dir, project_root

ACCENT = (154, 52, 18)
INK = (31, 41, 55)
GRAY = (107, 114, 128)
LIGHT = (239, 234, 226)


class OnePager(FPDF):
    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*GRAY)
        self.cell(
            0, 10,
            "r03-churn-defensible-evaluation - Self-initiated portfolio concept; not a client engagement.",
            new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C",
        )


def h2(pdf: OnePager, text: str) -> None:
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*ACCENT)
    pdf.cell(0, 8, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def body(pdf: OnePager, text: str) -> None:
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*INK)
    pdf.multi_cell(0, 5.5, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def bullets(pdf: OnePager, items) -> None:
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*INK)
    for item in items:
        pdf.cell(6, 5.5, "-")
        pdf.multi_cell(0, 5.5, item, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def main() -> Path:
    art = artifacts_dir()
    m = load_json(art / "metrics.json")
    audit = load_json(art / "audit.json")
    thr = float(m["threshold"]["threshold"])
    lr, gb = m["models"]["lr"]["test"], m["models"]["gbm_calibrated"]["test"]
    pv = m["models"]["prevalence"]["test"]

    pdf = OnePager("P", "mm", "A4")
    pdf.set_auto_page_break(True, 20)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*INK)
    pdf.multi_cell(0, 9, "Churn Risk Scoring\nwith Defensible Evaluation",
                   new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(*GRAY)
    pdf.cell(0, 7, "Telecom portfolio case study (R03) - static benchmark",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_draw_color(*ACCENT)
    pdf.set_line_width(0.8)
    pdf.line(10, pdf.get_y() + 1, 200, pdf.get_y() + 1)
    pdf.ln(5)

    h2(pdf, "Problem")
    body(pdf, "Retention teams want to know who might churn before it happens. "
              "This study predicts churn risk and shows exactly how far the scores "
              "can be trusted: locked label definition, leakage controls, baselines "
              "before any challenger, calibrated probabilities, and published errors.")

    h2(pdf, "Data")
    body(pdf, f"Public telecom snapshot, IBM telco-customer-churn (Apache 2.0): "
              f"{audit['n_rows']:,} customers, one row each, "
              f"{audit['label_counts']['Yes']:,} churners ({audit['prevalence']:.1%}). "
              "Cross-sectional, so this is a labeled static benchmark with no "
              "time-based claims.")

    h2(pdf, "Method")
    bullets(pdf, [
        "Stratified 60/20/20 customer-disjoint splits, seed 42.",
        "Preprocessing inside each pipeline, fit on train only.",
        "Baselines: prevalence, majority, logistic regression.",
        f"One limited gradient-boosting challenger + sigmoid calibration on development.",
        f"Threshold {thr:.4f} by max F1 on development, frozen for a single test report.",
    ])

    h2(pdf, "Results (untouched test set: 1,409 customers, 374 churners)")
    widths = (58, 30, 30, 30, 42)
    headers = ("Model", "PR-AUC", "ROC-AUC", "Brier", "Recall@300")
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_fill_color(*LIGHT)
    pdf.set_text_color(*INK)
    for w, h in zip(widths, headers):
        pdf.cell(w, 7, h, border=1, fill=True, align="C")
    pdf.ln()
    pdf.set_font("Helvetica", "", 10)
    rows = [
        ("Prevalence (no-skill)", f"{pv['pr_auc_no_skill']:.4f}", "0.5000",
         f"{pv['brier']:.4f}", "-"),
        ("Logistic regression", f"{lr['pr_auc']:.4f}", f"{lr['roc_auc']:.4f}",
         f"{lr['brier']:.4f}",
         f"{lr['recall_at_capacity']['captured_churners']}/{lr['recall_at_capacity']['total_churners']}"),
        ("Calibrated GBM", f"{gb['pr_auc']:.4f}", f"{gb['roc_auc']:.4f}",
         f"{gb['brier']:.4f}",
         f"{gb['recall_at_capacity']['captured_churners']}/{gb['recall_at_capacity']['total_churners']}"),
    ]
    for row in rows:
        for w, v in zip(widths, row):
            pdf.cell(w, 7, v, border=1, align="C")
        pdf.ln()

    if pdf.get_y() + 118 > 277:
        pdf.add_page()
    pdf.ln(3)
    pdf.image(str(art / "figures" / "pr_curve.png"), x=15, w=180)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*GRAY)
    pdf.cell(0, 6, "Precision-recall curves on the untouched test set.",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")

    h2(pdf, "Findings")
    bullets(pdf, [
        f"The challenger did not beat the baseline (PR-AUC {gb['pr_auc']:.4f} vs "
        f"{lr['pr_auc']:.4f}); the simpler model is the defensible pick.",
        f"At an illustrative review capacity of 300, logistic regression captures "
        f"{lr['recall_at_capacity']['captured_churners']} of "
        f"{lr['recall_at_capacity']['total_churners']} test churners.",
        "Errors concentrate in short-tenure month-to-month fiber accounts "
        "(over-flagged), while long-contract churners are mostly missed.",
    ])

    h2(pdf, "Limitations")
    bullets(pdf, [
        "Static snapshot: no dates, no observation windows, no temporal validity.",
        "Scores are associations, not causes and not intervention effects.",
        "Review capacity is illustrative; small-segment rates are uncertain.",
    ])

    h2(pdf, "Reproduce")
    pdf.set_font("Courier", "", 9)
    pdf.set_text_color(*INK)
    pdf.multi_cell(0, 5, "pip install -r requirements.txt\n"
                         "python scripts/train_evaluate.py\n"
                         "python -m streamlit run app.py",
                   new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(2)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*GRAY)
    pdf.cell(0, 6, "Built by fotroslab (github.com/fotroslab).",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    out = project_root() / "R03_Churn_Evaluation_OnePager.pdf"
    pdf.output(out)
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    return out


if __name__ == "__main__":
    main()
