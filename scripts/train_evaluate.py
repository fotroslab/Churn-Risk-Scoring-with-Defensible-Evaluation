"""End-to-end training + evaluation for R03 (static benchmark).

Writes: processed splits, model bundle, metrics, scores, error analysis,
figures, Power BI extension input, and generated reports with real numbers.
Run from the project root:  python scripts/train_evaluate.py
"""

import json
import platform
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.artifacts import ensure_dirs, save_json  # noqa: E402
from src.config import (  # noqa: E402
    CALIBRATION_METHOD,
    GBM_PARAMS,
    ID_COLUMN,
    LR_PARAMS,
    N_CALIBRATION_BINS,
    PROJECT_ID,
    RANDOM_STATE,
    REVIEW_CAPACITY_K,
    TARGET_COLUMN,
    THRESHOLD_POLICY,
    artifacts_dir,
    docs_dir,
    figures_dir,
    processed_dir,
    project_root,
    raw_data_path,
)
from src.data import audit_raw, build_feature_table, load_raw  # noqa: E402
from src.evaluation import (  # noqa: E402
    calibration_table,
    error_samples,
    find_max_f1_threshold,
    metrics_at_threshold,
    pr_points,
    prob_metrics,
    rank_metrics,
    recall_at_capacity,
    segment_report,
)
from src.models import (  # noqa: E402
    build_gbm_pipeline,
    build_lr_pipeline,
    fit_calibrated_on_development,
)
from src.splits import make_stratified_splits  # noqa: E402

COLOR_A = "#1F77B4"  # blue, circles, solid
COLOR_B = "#D95F02"  # vermilion, squares, dashed
plt.rcParams.update({"figure.dpi": 140, "font.size": 10})


def add_tenure_band(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["tenure_band"] = pd.cut(
        out["tenure"].astype(float),
        bins=[-1, 12, 24, 48, 100],
        labels=["0-12", "13-24", "25-48", "49-72"],
    ).astype(str)
    return out


def fig_pr_curve(pr_lr, pr_gbm, ap_lr, ap_gbm, prevalence, path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(pr_lr["recall"], pr_lr["precision"], color=COLOR_A, marker="o",
            markevery=80, linestyle="-", label=f"Logistic regression (AP={ap_lr:.3f})")
    ax.plot(pr_gbm["recall"], pr_gbm["precision"], color=COLOR_B, marker="s",
            markevery=80, linestyle="--", label=f"Calibrated GBM (AP={ap_gbm:.3f})")
    ax.axhline(prevalence, color="gray", linestyle=":", label=f"No-skill (prev={prevalence:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves on the untouched test set")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_calibration(cal_lr, cal_gbm, brier_lr, brier_gbm, path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(cal_lr["mean_predicted"], cal_lr["fraction_positive"], color=COLOR_A,
            marker="o", linestyle="-", label=f"Logistic regression (Brier={brier_lr:.3f})")
    ax.plot(cal_gbm["mean_predicted"], cal_gbm["fraction_positive"], color=COLOR_B,
            marker="s", linestyle="--", label=f"Calibrated GBM (Brier={brier_gbm:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of actual churners")
    ax.set_title("Calibration (reliability) on the untouched test set")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_confusion(stats: dict, path) -> None:
    mat = np.array([[stats["tn"], stats["fp"]], [stats["fn"], stats["tp"]]])
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.matshow(mat, cmap="Blues")
    for (i, j), v in np.ndenumerate(mat):
        color = "white" if v > mat.max() / 2 else "black"
        ax.text(j, i, f"{v}", ha="center", va="center", fontsize=14, color=color)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Predicted: stay", "Predicted: churn"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Actual: stay", "Actual: churn"])
    ax.set_title(f"Confusion matrix on development (threshold={stats['threshold']:.3f})")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_segment_recall(seg: pd.DataFrame, path) -> None:
    part = seg[seg["segment"] == "Contract"].copy()
    part = part.sort_values("recall", ascending=True)
    labels = [f"{r['level']} (n={r['n']}, prev={r['prevalence']:.2f})"
              for _, r in part.iterrows()]
    y = np.arange(len(part))
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    bars = ax.barh(y, part["recall"], color=COLOR_A, edgecolor="black", label="Recall")
    ax.scatter(part["fpr"], y, color=COLOR_B, marker="D", s=70,
               edgecolors="black", zorder=3, label="False-positive rate")
    for i, v in enumerate(part["recall"]):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Rate at the frozen development threshold")
    ax.set_title("Test-set recall and false-positive rate by contract type")
    ax.set_xlim(0, 1.05)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    _ = bars


def main() -> dict:
    root = project_root()
    ensure_dirs(processed_dir(), artifacts_dir(), figures_dir(), docs_dir())

    # 1. Load + audit.
    raw = load_raw(raw_data_path())
    audit = audit_raw(raw)

    # 2. Feature table (pre-cutoff features only; forbidden columns rejected).
    X, y, ids = build_feature_table(raw)

    # 3. Splits + processed snapshots.
    split_res = make_stratified_splits(ids, y)
    splits = split_res["splits"]
    manifest = split_res["manifest"]
    for name, idx in splits.items():
        frame = X.iloc[idx].copy()
        frame.insert(0, TARGET_COLUMN, y.iloc[idx].to_numpy())
        frame.insert(0, ID_COLUMN, ids.iloc[idx].to_numpy())
        frame.to_csv(processed_dir() / f"{name}.csv", index=False)

    Xtr, ytr = X.iloc[splits["train"]], y.iloc[splits["train"]]
    Xdev, ydev = X.iloc[splits["development"]], y.iloc[splits["development"]]
    Xte, yte = X.iloc[splits["test"]], y.iloc[splits["test"]]
    prevalence_train = float(ytr.mean())

    # 4. Fit: LR baseline + one limited GBM, then calibration on development.
    lr = build_lr_pipeline().fit(Xtr, ytr)
    gbm_base = build_gbm_pipeline().fit(Xtr, ytr)
    stats_before = gbm_base.named_steps["pre"].transformers_[0][1] \
        .named_steps["impute"].statistics_.copy()
    gbm = fit_calibrated_on_development(gbm_base, Xdev, ydev)
    stats_after = gbm_base.named_steps["pre"].transformers_[0][1] \
        .named_steps["impute"].statistics_
    calibration_kept_base_frozen = bool(np.array_equal(stats_before, stats_after))

    p_lr_dev = lr.predict_proba(Xdev)[:, 1]
    p_lr_te = lr.predict_proba(Xte)[:, 1]
    p_gbm_dev = gbm.predict_proba(Xdev)[:, 1]
    p_gbm_te = gbm.predict_proba(Xte)[:, 1]

    # 5. Threshold on development only (frozen for test).
    thr = find_max_f1_threshold(ydev, p_gbm_dev)
    threshold = float(thr["threshold"])

    # 6. Metrics per split.
    def constant_prev_metrics(y_split):
        p = np.full(len(y_split), prevalence_train)
        m = {"pr_auc_no_skill": float(np.mean(y_split)), "roc_auc_no_skill": 0.5}
        m.update(prob_metrics(y_split, p))
        return m

    def majority_metrics(y_split):
        y = np.asarray(y_split).astype(int)
        return {
            "tn": int((y == 0).sum()), "fp": 0,
            "fn": int((y == 1).sum()), "tp": 0,
            "accuracy": float((y == 0).mean()),
            "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "note": "Constant hard labels; ranking/probability metrics not applicable.",
        }

    metrics = {"models": {}, "threshold": thr, "review_capacity_k": REVIEW_CAPACITY_K}
    for split_name, y_s, plr, pgbm in (("development", ydev, p_lr_dev, p_gbm_dev),
                                       ("test", yte, p_lr_te, p_gbm_te)):
        metrics["models"].setdefault("prevalence", {})[split_name] = \
            constant_prev_metrics(y_s)
        metrics["models"].setdefault("majority", {})[split_name] = majority_metrics(y_s)
        for model_name, p in (("lr", plr), ("gbm_calibrated", pgbm)):
            m = {}
            m.update(rank_metrics(y_s, p))
            m.update(prob_metrics(y_s, p))
            m["at_frozen_threshold"] = metrics_at_threshold(y_s, p, threshold)
            m["recall_at_capacity"] = recall_at_capacity(y_s, p, REVIEW_CAPACITY_K)
            metrics["models"].setdefault(model_name, {})[split_name] = m

    # 7. Test eval frame, segments, error samples.
    eval_te = Xte.copy()
    eval_te["customer_id"] = ids.iloc[splits["test"]].to_numpy()
    eval_te["label"] = yte.to_numpy()
    eval_te["p_lr"] = p_lr_te
    eval_te["p_gbm"] = p_gbm_te
    eval_te["flagged"] = (p_gbm_te >= threshold).astype(int)
    eval_te = add_tenure_band(eval_te)
    eval_te["SeniorCitizen"] = eval_te["SeniorCitizen"].astype(int).map({0: "No", 1: "Yes"})

    seg_frames = []
    for col in ("Contract", "InternetService", "tenure_band", "SeniorCitizen"):
        seg_frames.append(segment_report(eval_te, col, "p_gbm", "label", threshold))
    segments = pd.concat(seg_frames, ignore_index=True)
    fp = error_samples(eval_te, "fp", 8)
    fn = error_samples(eval_te, "fn", 8)

    # 8. Figures (test set; confusion on development).
    figs = figures_dir()
    pr_lr = pr_points(yte, p_lr_te)
    pr_gbm = pr_points(yte, p_gbm_te)
    cal_lr = calibration_table(yte, p_lr_te, N_CALIBRATION_BINS)
    cal_gbm = calibration_table(yte, p_gbm_te, N_CALIBRATION_BINS)
    m_te = metrics["models"]
    fig_pr_curve(pr_lr, pr_gbm, m_te["lr"]["test"]["pr_auc"],
                 m_te["gbm_calibrated"]["test"]["pr_auc"],
                 float(yte.mean()), figs / "pr_curve.png")
    fig_calibration(cal_lr, cal_gbm, m_te["lr"]["test"]["brier"],
                    m_te["gbm_calibrated"]["test"]["brier"], figs / "calibration.png")
    fig_confusion(metrics["models"]["gbm_calibrated"]["development"]["at_frozen_threshold"],
                  figs / "confusion_dev.png")
    fig_segment_recall(segments, figs / "segment_recall.png")

    # 9. Persist artifacts.
    art = artifacts_dir()
    joblib.dump(
        {"lr": lr, "gbm": gbm, "prevalence": prevalence_train,
         "threshold": threshold,
         "feature_columns": list(X.columns)},
        art / "model_bundle.joblib",
    )
    import sklearn  # noqa: E402
    import pandas as _pd  # noqa: E402
    import numpy as _np  # noqa: E402

    metrics["versions"] = {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": _pd.__version__,
        "numpy": _np.__version__,
    }
    metrics["label_gate"] = {
        "path": "static_benchmark",
        "temporal_validity": False,
        "calibration_base_kept_frozen": calibration_kept_base_frozen,
        "calibration_method": CALIBRATION_METHOD,
        "gbm_params": GBM_PARAMS,
        "lr_params": LR_PARAMS,
        "random_state": RANDOM_STATE,
    }
    save_json(metrics, art / "metrics.json")
    save_json(audit, art / "audit.json")
    save_json(manifest, art / "split_manifest.json")
    pr_lr.to_csv(art / "pr_curve_lr_test.csv", index=False)
    pr_gbm.to_csv(art / "pr_curve_gbm_test.csv", index=False)
    cal_lr.to_csv(art / "calibration_lr_test.csv", index=False)
    cal_gbm.to_csv(art / "calibration_gbm_test.csv", index=False)
    eval_te.to_csv(art / "test_scores.csv", index=False)
    segments.to_csv(art / "segments_test.csv", index=False)
    fp.to_csv(art / "fp_examples.csv", index=False)
    fn.to_csv(art / "fn_examples.csv", index=False)

    # Power BI extension input (dev + test scored rows, anonymized ids).
    eval_dev = Xdev.copy()
    eval_dev["customer_id"] = ids.iloc[splits["development"]].to_numpy()
    eval_dev["label"] = ydev.to_numpy()
    eval_dev["p_lr"] = p_lr_dev
    eval_dev["p_gbm"] = p_gbm_dev
    eval_dev["flagged"] = (p_gbm_dev >= threshold).astype(int)
    eval_dev = add_tenure_band(eval_dev)
    pb_cols = ["customer_id", "label", "p_lr", "p_gbm", "flagged",
               "Contract", "InternetService", "tenure_band", "tenure",
               "MonthlyCharges", "TotalCharges"]
    pb = pd.concat(
        [eval_dev.assign(split="development")[pb_cols],
         eval_te.assign(split="test")[pb_cols]],
        ignore_index=True,
    )
    pb.to_csv(art / "powerbi_customer_scores.csv", index=False)

    # 10. Generated reports with real numbers.
    write_generated_reports(metrics, manifest, audit, segments, threshold)

    summary = {
        "project": PROJECT_ID,
        "label_path": "static_benchmark",
        "threshold": threshold,
        "test": {
            "lr": {k: m_te["lr"]["test"][k] for k in ("pr_auc", "roc_auc", "brier")},
            "gbm_calibrated": {k: m_te["gbm_calibrated"]["test"][k]
                               for k in ("pr_auc", "roc_auc", "brier")},
            "gbm_recall_at_300": m_te["gbm_calibrated"]["test"]["recall_at_capacity"],
        },
        "artifacts": str(art),
    }
    print(json.dumps(summary, indent=2))
    return summary


def write_generated_reports(metrics, manifest, audit, segments, threshold) -> None:
    docs = docs_dir()
    lines = [
        "# Split manifest (generated)",
        "",
        "Method: stratified shuffle split, one row per customer, customer-disjoint parts.",
        f"Seed: {manifest['random_state']}. Temporal validity: none (static benchmark).",
        "",
        "| Split | Rows | Churners | Prevalence |",
        "| --- | --- | --- | --- |",
    ]
    for name in ("train", "development", "test"):
        s = manifest["splits"][name]
        lines.append(f"| {name} | {s['n']} | {s['positives']} | {s['prevalence']:.4f} |")
    lines += [
        "",
        f"Customer overlap between splits: {manifest['customer_overlap_between_splits']}.",
        f"Coverage: {manifest['coverage_unique']} unique of {manifest['coverage_rows']} rows.",
        "",
        "Policy: preprocessing and calibration were fit on train/development only; "
        "the test split stayed untouched until final reporting. The decision threshold "
        f"({threshold:.4f}) was selected on development ({THRESHOLD_POLICY}).",
    ]
    (docs / "SPLIT_MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def model_block(name: str) -> list:
        out = [f"## {name}", ""]
        for split in ("development", "test"):
            m = metrics["models"][name][split]
            if name == "prevalence":
                out += [
                    f"### {split}",
                    "",
                    f"- PR-AUC (no-skill reference): {m['pr_auc_no_skill']:.4f}",
                    f"- ROC-AUC (no-skill reference): {m['roc_auc_no_skill']:.4f}",
                    f"- Brier: {m['brier']:.4f}",
                    f"- Log loss: {m['log_loss']:.4f}",
                    "",
                ]
            elif name == "majority":
                out += [
                    f"### {split}",
                    "",
                    f"- Accuracy: {m['accuracy']:.4f}",
                    f"- TN/FP/FN/TP: {m['tn']}/{m['fp']}/{m['fn']}/{m['tp']}",
                    f"- {m['note']}",
                    "",
                ]
            else:
                t = m["at_frozen_threshold"]
                r = m["recall_at_capacity"]
                out += [
                    f"### {split}",
                    "",
                    f"- PR-AUC: {m['pr_auc']:.4f}",
                    f"- ROC-AUC: {m['roc_auc']:.4f}",
                    f"- Brier: {m['brier']:.4f}",
                    f"- Log loss: {m['log_loss']:.4f}",
                    f"- At frozen threshold {t['threshold']:.4f}: "
                    f"precision={t['precision']:.4f}, recall={t['recall']:.4f}, "
                    f"F1={t['f1']:.4f}, TN/FP/FN/TP={t['tn']}/{t['fp']}/{t['fn']}/{t['tp']}",
                    f"- Recall at illustrative capacity k={r['k']}: "
                    f"{r['captured_churners']}/{r['total_churners']} churners "
                    f"(recall={r['recall']:.4f}, precision@k={r['precision_at_k']:.4f})",
                    "",
                ]
        return out

    base = [
        "# Baseline report (generated)",
        "",
        "Baselines: train prevalence (constant probability) and majority vote "
        "(constant hard label), plus the Logistic Regression reference below.",
        "",
    ]
    base += model_block("prevalence") + model_block("majority")
    (docs / "BASELINE_REPORT.md").write_text("\n".join(base) + "\n", encoding="utf-8")

    rep = [
        "# Model report (generated)",
        "",
        "Candidate: Logistic Regression baseline vs one limited gradient-boosting",
        "model with Platt (sigmoid) calibration fit on development. The test split",
        "was untouched until final reporting.",
        "",
        f"Frozen threshold: {threshold:.4f} ({metrics['threshold']['policy']}, "
        f"dev F1={metrics['threshold']['f1']:.4f}).",
        f"Calibration base kept frozen: "
        f"{metrics['label_gate']['calibration_base_kept_frozen']}.",
        "",
    ]
    rep += model_block("lr") + model_block("gbm_calibrated")
    rep += [
        "## Segment error summary (test, calibrated GBM, frozen threshold)",
        "",
        "Full table: `artifacts/segments_test.csv`. FP/FN examples: "
        "`artifacts/fp_examples.csv`, `artifacts/fn_examples.csv`.",
        "",
        "| Segment | Level | n | Prevalence | Recall | FPR | Brier |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in segments.iterrows():
        rep.append(
            f"| {row['segment']} | {row['level']} | {row['n']} | "
            f"{row['prevalence']:.4f} | {row['recall']:.4f} | {row['fpr']:.4f} | "
            f"{row['brier']:.4f} |"
        )
    rep += [
        "",
        "Model reasons are associations with predicted risk, not causes of churn",
        "and not measures of intervention effect.",
    ]
    (docs / "MODEL_REPORT.md").write_text("\n".join(rep) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
