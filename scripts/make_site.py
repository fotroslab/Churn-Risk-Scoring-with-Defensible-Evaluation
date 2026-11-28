"""Build the single-file project website from executed artifacts.

Run from the project root:  python scripts/make_site.py
Output: index.html (project root). Self-contained: inline CSS, embedded
images, no dependencies, no JavaScript. GitHub Pages ready.
"""

import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.artifacts import load_json
from src.config import artifacts_dir, figures_dir, project_root

CSS = """
:root { --paper:#FAFAF7; --card:#FFFFFF; --ink:#1F2937; --muted:#6B7280;
  --line:#E5DFD3; --accent:#9A3412; --accent-soft:#F5E8DE; }
* { box-sizing:border-box; }
body { margin:0; background:var(--paper); color:var(--ink);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  line-height:1.6; }
a { color:var(--accent); }
a:focus-visible { outline:3px solid var(--accent); outline-offset:2px; }
.nav { position:sticky; top:0; background:var(--ink); display:flex; z-index:10; }
.nav a { flex:1; text-align:center; color:#fff; text-decoration:none;
  padding:0.7rem 0.2rem; font-size:0.85rem; border-right:1px solid #374151; }
.nav a:last-child { border-right:none; }
.nav a:hover { background:var(--accent); }
.wrap { max-width:1020px; margin:0 auto; padding:2rem 1.25rem 3rem 1.25rem; }
.hero { background:var(--ink); color:#fff; border-radius:12px; padding:2.2rem;
  margin:1rem 0 2rem 0; }
.hero h1 { margin:0 0 0.4rem 0; font-size:2rem; line-height:1.2; }
.hero p.sub { margin:0 0 1.2rem 0; color:#D1D5DB; font-size:1.05rem; }
.badges { display:grid; grid-template-columns:repeat(4,1fr); gap:0.8rem; }
.badge { background:#374151; border-radius:8px; padding:0.7rem 0.9rem; min-height:86px; }
.badge .v { font-size:1.35rem; font-weight:700; }
.badge .l { font-size:0.78rem; color:#D1D5DB; }
.btns { margin-top:1.2rem; display:flex; gap:0.8rem; flex-wrap:wrap; }
.btn { display:inline-block; background:var(--accent); color:#fff; text-decoration:none;
  padding:0.6rem 1.2rem; border-radius:8px; font-weight:600; }
.btn.ghost { background:transparent; border:2px solid #fff; }
section { margin:0 0 2.2rem 0; }
h2 { color:var(--accent); border-bottom:2px solid var(--line); padding-bottom:0.4rem; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px;
  padding:1.1rem 1.3rem; margin:0.9rem 0; }
.grid2 { display:grid; grid-template-columns:1fr 1fr; gap:0.9rem; }
.grid3 { display:grid; grid-template-columns:repeat(3,1fr); gap:0.9rem; }
table { border-collapse:collapse; width:100%; margin:0.8rem 0; font-size:0.93rem; }
th, td { border:1px solid var(--line); padding:0.5rem 0.6rem; text-align:center; }
th { background:var(--accent-soft); }
td:first-child, th:first-child { text-align:left; }
figure { margin:1rem 0; background:var(--card); border:1px solid var(--line);
  border-radius:10px; padding:1rem; }
figure img { width:100%; height:auto; display:block; }
figcaption { color:var(--muted); font-size:0.88rem; margin-top:0.6rem; text-align:center; }
code.block { display:block; background:var(--ink); color:#F9FAFB; border-radius:8px;
  padding:1rem 1.2rem; white-space:pre; overflow-x:auto; font-size:0.9rem; }
footer { color:var(--muted); font-size:0.88rem; border-top:1px solid var(--line);
  padding-top:1rem; text-align:center; }
@media (max-width:760px) {
  .badges { grid-template-columns:repeat(2,1fr); }
  .grid2, .grid3 { grid-template-columns:1fr; }
  .hero h1 { font-size:1.5rem; }
  .nav a { font-size:0.72rem; }
}
"""


def img(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def main() -> Path:
    art = artifacts_dir()
    figs = figures_dir()
    m = load_json(art / "metrics.json")
    audit = load_json(art / "audit.json")
    manifest = load_json(art / "split_manifest.json")
    segs = __import__("pandas").read_csv(art / "segments_test.csv")

    thr = float(m["threshold"]["threshold"])
    lr = m["models"]["lr"]["test"]
    gb = m["models"]["gbm_calibrated"]["test"]
    pv = m["models"]["prevalence"]["test"]
    sp = manifest["splits"]
    t = lr["at_frozen_threshold"]
    rc = lr["recall_at_capacity"]

    seg_rows = "\n".join(
        f"<tr><td>{r['segment']} / {r['level']}</td><td>{r['n']}</td>"
        f"<td>{r['prevalence']:.3f}</td><td>{r['recall']:.2f}</td>"
        f"<td>{r['fpr']:.2f}</td><td>{r['brier']:.3f}</td></tr>"
        for _, r in segs.iterrows()
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Churn Risk Scoring with Defensible Evaluation (R03)</title>
<style>{CSS}</style>
</head>
<body>
<nav class="nav" aria-label="Sections">
<a href="#problem">Problem</a><a href="#data">Data</a><a href="#method">Method</a>
<a href="#results">Results</a><a href="#before-after">Before/After</a>
<a href="#errors">Errors</a><a href="#limits">Limits</a><a href="#reproduce">Reproduce</a>
</nav>
<div class="wrap">
<header class="hero">
<h1>Churn Risk Scoring with Defensible Evaluation</h1>
<p class="sub">Telecom portfolio case study (R03) - a static benchmark that reports
what its scores can and cannot support.</p>
<div class="badges">
<div class="badge"><div class="v">{audit['n_rows']:,}</div><div class="l">customers, one row each</div></div>
<div class="badge"><div class="v">{audit['prevalence']:.1%}</div><div class="l">churn rate ({audit['label_counts']['Yes']:,} churners)</div></div>
<div class="badge"><div class="v">{lr['pr_auc']:.3f}</div><div class="l">test PR-AUC (logistic regression)</div></div>
<div class="badge"><div class="v">{lr['brier']:.3f}</div><div class="l">test Brier (lower is better)</div></div>
</div>
<div class="btns">
<a class="btn" href="R03_Churn_Walkthrough_EN.pdf">Full walkthrough (PDF)</a>
<a class="btn ghost" href="R03_Churn_Evaluation_OnePager.pdf">Two-page summary (PDF)</a>
</div>
</header>

<section id="problem"><h2>1. The problem</h2>
<div class="card"><p>A telecom business loses money every time a customer leaves. Managers
want to know who is likely to churn before it happens, so a limited review team can
spend its time where it matters.</p>
<p>The trap: most churn demos hide the hard parts - vague labels, features that leak
the future, metrics that flatter imbalanced data, unproven campaign claims. This
project does the unglamorous work first and publishes its own limits.</p></div>
</section>

<section id="data"><h2>2. The data</h2>
<div class="card"><p>One public cross-sectional snapshot from IBM's telco-customer-churn
project, <strong>Apache License 2.0</strong>, pinned commit d5371f5. 19 service and
account features, binary churn label, opaque vendor ids, no dates, no post-churn
columns (verified).</p></div>
<div class="grid3">
<div class="card"><strong>Account</strong><br>tenure, contract, billing, payment method</div>
<div class="card"><strong>Services</strong><br>phone, internet, security, support, streaming</div>
<div class="card"><strong>Charges + label</strong><br>monthly / total charges, churn Yes/No</div>
</div>
<div class="card"><strong>Audit:</strong> zero duplicate ids; 11 legitimate TotalCharges
blanks (all tenure 0, imputed inside the pipeline); zero negatives. Because there is no
time dimension, this is a labeled <strong>static benchmark</strong>: no time-based claims.</div>
</section>

<section id="method"><h2>3. The method</h2>
<div class="grid2">
<div class="card"><strong>1. Lock the label gate</strong><br>Eligible customers, pre-cutoff
features, forbidden post-churn columns - before any model.</div>
<div class="card"><strong>2. Split honestly</strong><br>Stratified 60/20/20, seed 42:
train {sp['train']['n']:,}, development {sp['development']['n']:,}, test {sp['test']['n']:,}.
Customer-disjoint, verified.</div>
<div class="card"><strong>3. Baselines first</strong><br>Prevalence, majority vote, and
logistic regression (C=1.0) with in-pipeline preprocessing fit on train only.</div>
<div class="card"><strong>4. One challenger</strong><br>Limited gradient boosting
(150 rounds, max 31 leaves) + sigmoid calibration on development.
Threshold {thr:.4f} by max F1 on development, frozen for one test report.</div>
</div>
<div class="card">Tools: Python, pandas, scikit-learn, matplotlib, Streamlit.
CPU only, no GPU, no external services, no secrets.</div>
</section>

<section id="results"><h2>4. Results (untouched test set: 1,409 customers, 374 churners)</h2>
<table>
<tr><th>Model</th><th>PR-AUC</th><th>ROC-AUC</th><th>Brier</th><th>Recall@300</th></tr>
<tr><td>Prevalence (no-skill)</td><td>{pv['pr_auc_no_skill']:.4f}</td><td>0.5000</td>
<td>{pv['brier']:.4f}</td><td>-</td></tr>
<tr><td>Logistic regression</td><td>{lr['pr_auc']:.4f}</td><td>{lr['roc_auc']:.4f}</td>
<td>{lr['brier']:.4f}</td>
<td>{rc['captured_churners']}/{rc['total_churners']} = {rc['recall']:.4f}</td></tr>
<tr><td>Calibrated GBM</td><td>{gb['pr_auc']:.4f}</td><td>{gb['roc_auc']:.4f}</td>
<td>{gb['brier']:.4f}</td>
<td>{gb['recall_at_capacity']['captured_churners']}/{gb['recall_at_capacity']['total_churners']} =
{gb['recall_at_capacity']['recall']:.4f}</td></tr>
</table>
<div class="card">Honest headline: the challenger did not beat the baseline
(PR-AUC {gb['pr_auc']:.4f} vs {lr['pr_auc']:.4f}; Brier {gb['brier']:.4f} vs
{lr['brier']:.4f}), so the simpler model is the recommendation. At the frozen
threshold: precision {t['precision']:.4f}, recall {t['recall']:.4f}, F1 {t['f1']:.4f}
(TN/FP/FN/TP {t['tn']}/{t['fp']}/{t['fn']}/{t['tp']}).</div>
<figure><img src="{img(figs / 'pr_curve.png')}" alt="Precision-recall curves on the test set">
<figcaption>Precision-recall curves on the untouched test set.</figcaption></figure>
<figure><img src="{img(figs / 'calibration.png')}" alt="Calibration plot on the test set">
<figcaption>Calibration on the untouched test set: closer to the diagonal is better.</figcaption></figure>
</section>

<section id="before-after"><h2>5. Before vs After on the same data</h2>
<div class="card"><strong>Before</strong> = no model: flag nobody (majority rule) and predict
the overall churn rate. <strong>After</strong> = the logistic regression model. Same test
customers, same denominators.</div>
<table>
<tr><th>Measure (test)</th><th>Before</th><th>After</th></tr>
<tr><td>Ranking quality (PR-AUC)</td><td>{pv['pr_auc_no_skill']:.4f}</td><td>{lr['pr_auc']:.4f}</td></tr>
<tr><td>Probability error (Brier, lower better)</td><td>{pv['brier']:.4f}</td><td>{lr['brier']:.4f}</td></tr>
<tr><td>Churners found in top 300</td><td>0/{rc['total_churners']}</td>
<td>{rc['captured_churners']}/{rc['total_churners']}</td></tr>
<tr><td>F1 at threshold</td><td>0.0000</td><td>{t['f1']:.4f}</td></tr>
</table>
<figure><img src="{img(figs / 'before_after.png')}" alt="Before versus after comparison charts">
<figcaption>Before (no model) vs After (model), per-measure scales.</figcaption></figure>
</section>

<section id="errors"><h2>6. Where it fails</h2>
<div class="card">Short-tenure month-to-month fiber accounts are over-flagged
(contract FPR 0.57), while churners on long contracts are mostly missed. The two-year
test segment holds only 9 churners, so its 0.00 recall is honest but uncertain.</div>
<figure><img src="{img(figs / 'segment_recall.png')}" alt="Recall and false positive rate by contract">
<figcaption>Recall and false-positive rate by contract type (test).</figcaption></figure>
<table>
<tr><th>Segment / level</th><th>n</th><th>Churn</th><th>Recall</th><th>FPR</th><th>Brier</th></tr>
{seg_rows}
</table>
</section>

<section id="limits"><h2>7. Limitations</h2>
<div class="card"><ul>
<li>Static benchmark: no dates, windows, or label maturity; no temporal validity.</li>
<li>Fictional vendor data: scores are associations, not causes or intervention effects.</li>
<li>Review capacity is illustrative; small-segment rates are uncertain.</li>
<li>Never present scores as observed behavior, revenue, or audit evidence.</li>
</ul></div>
</section>

<section id="reproduce"><h2>8. Reproduce</h2>
<code class="block">pip install -r requirements.txt
python scripts/train_evaluate.py
python scripts/smoke_test.py
python -m streamlit run app.py</code>
</section>

<footer>Built by <a href="https://github.com/fotroslab">fotroslab</a>.
Self-initiated portfolio concept; not a client engagement.</footer>
</div>
</body>
</html>
"""

    out = project_root() / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    return out


if __name__ == "__main__":
    main()
