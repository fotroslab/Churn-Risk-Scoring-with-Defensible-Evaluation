"""Validated single/batch inference over the locked schema."""

import joblib
import pandas as pd

from .schema import SchemaError, validate_inference_frame  # noqa: F401 (re-exported)


def load_bundle(path):
    bundle = joblib.load(path)
    for key in ("lr", "gbm", "prevalence", "threshold", "feature_columns"):
        if key not in bundle:
            raise SchemaError(f"Model bundle is missing '{key}'. Re-run training.")
    return bundle


def predict_frame(bundle, df: pd.DataFrame, id_series=None) -> pd.DataFrame:
    """Score validated customer rows. Returns ids (if given) + probabilities + flag."""
    X = validate_inference_frame(df)
    p_lr = bundle["lr"].predict_proba(X)[:, 1]
    p_gbm = bundle["gbm"].predict_proba(X)[:, 1]
    out = pd.DataFrame(
        {
            "p_lr": p_lr,
            "p_gbm": p_gbm,
            "p_prevalence": float(bundle["prevalence"]),
            "flagged": (p_gbm >= float(bundle["threshold"])).astype(int),
        }
    )
    if id_series is not None:
        ids = pd.Series(id_series).reset_index(drop=True)
        if len(ids) != len(out):
            raise SchemaError("id_series length does not match the inference frame.")
        out.insert(0, "customer_id", ids.astype(str))
    return out
