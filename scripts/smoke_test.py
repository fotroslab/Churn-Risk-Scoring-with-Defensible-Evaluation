"""Smoke test: artifacts load, inference works, schema guards hold.

Run from the project root:  python scripts/smoke_test.py
Exit 0 = pass, exit 1 = fail. Prints one line per check.
"""

import py_compile
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.artifacts import load_json  # noqa: E402
from src.config import artifacts_dir, processed_dir, project_root  # noqa: E402
from src.inference import predict_frame  # noqa: E402
from src.schema import FEATURE_COLUMNS, SchemaError, validate_inference_frame  # noqa: E402

FAILURES = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}".rstrip())
    if not ok:
        FAILURES.append(name)


def main() -> int:
    art = artifacts_dir()
    required = [
        "model_bundle.joblib", "metrics.json", "audit.json", "split_manifest.json",
        "test_scores.csv", "segments_test.csv", "fp_examples.csv", "fn_examples.csv",
        "powerbi_customer_scores.csv",
        "figures/pr_curve.png", "figures/calibration.png",
        "figures/confusion_dev.png", "figures/segment_recall.png",
        "figures/before_after.png",
    ]
    for rel in required:
        check(f"artifact:{rel}", (art / rel).exists())

    root = project_root()
    for rel in ("R03_Churn_Walkthrough_EN.pdf", "R03_Churn_Evaluation_OnePager.pdf",
                "index.html"):
        check(f"employer:{rel}", (root / rel).exists())

    metrics = load_json(art / "metrics.json")
    te = metrics["models"]["gbm_calibrated"]["test"]
    check("metrics:keys", all(k in te for k in ("pr_auc", "roc_auc", "brier", "log_loss")))
    check("metrics:ranges",
          0.0 < te["pr_auc"] < 1.0 and 0.0 <= te["brier"] <= 1.0,
          f"pr_auc={te['pr_auc']:.4f} brier={te['brier']:.4f}")
    check("metrics:no_overlap",
          metrics is not None and load_json(art / "split_manifest.json")
          ["customer_overlap_between_splits"] is False)

    bundle = joblib.load(art / "model_bundle.joblib")
    sample = pd.read_csv(processed_dir() / "test.csv").head(5)
    X = sample[FEATURE_COLUMNS]
    ids = sample["customer_id"]
    preds = predict_frame(bundle, X, ids)
    check("inference:shape", len(preds) == 5 and list(preds.columns)[:4] ==
          ["customer_id", "p_lr", "p_gbm", "p_prevalence"])
    check("inference:range",
          bool(((preds["p_gbm"] >= 0) & (preds["p_gbm"] <= 1)).all()))
    check("inference:flagged_binary", bool(preds["flagged"].isin([0, 1]).all()))

    # Incomplete record: NaNs must score, not crash.
    incomplete = X.head(1).copy()
    incomplete.loc[:, "TotalCharges"] = float("nan")
    p = predict_frame(bundle, incomplete)
    check("inference:incomplete_row", bool(0.0 <= p["p_gbm"].iloc[0] <= 1.0))

    for bad_name, frame in (
        ("empty", X.head(0)),
        ("missing_col", X.drop(columns=["tenure"])),
    ):
        try:
            validate_inference_frame(frame)
            check(f"schema:{bad_name}_rejected", False)
        except SchemaError:
            check(f"schema:{bad_name}_rejected", True)

    with_extra = X.head(2).copy()
    with_extra["unrelated_extra"] = "x"
    try:
        out = validate_inference_frame(with_extra)
        check("schema:extra_dropped", "unrelated_extra" not in out.columns)
    except SchemaError as exc:  # pragma: no cover
        check("schema:extra_dropped", False, str(exc))

    for rel in ("app.py", "src/config.py", "src/schema.py", "src/data.py",
                "src/splits.py", "src/models.py", "src/evaluation.py",
                "src/inference.py", "src/artifacts.py",
                "scripts/train_evaluate.py", "scripts/smoke_test.py",
                "scripts/make_onepager.py", "scripts/make_walkthrough_en.py",
                "scripts/make_site.py"):
        try:
            py_compile.compile(str(root / rel), doraise=True)
            check(f"compile:{rel}", True)
        except Exception as exc:  # pragma: no cover
            check(f"compile:{rel}", False, str(exc))

    print(f"smoke: {len(FAILURES)} failures")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
