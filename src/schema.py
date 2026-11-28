"""Locked schema: raw columns, feature columns, forbidden future/post-churn guards."""

import pandas as pd

from .config import ID_COLUMN, LABEL_MAP, TARGET_COLUMN


class SchemaError(ValueError):
    """Raised when input data violates the locked schema."""


RAW_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]

# Everything except the opaque id and the label is a pre-cutoff snapshot feature.
FEATURE_COLUMNS = [c for c in RAW_COLUMNS if c not in ("customerID", "Churn")]

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES = [c for c in FEATURE_COLUMNS if c not in NUMERIC_FEATURES]

# Columns that must never become features: post-churn or future information.
FORBIDDEN_EXACT = {
    "cancellation_reason",
    "cancel_reason",
    "churn_reason",
    "post_churn_status",
    "post_churn",
    "future_feature",
}
FORBIDDEN_SUBSTRINGS = ("post_churn", "post-churn", "cancellation", "churn_reason", "_future")


def validate_raw_columns(df: pd.DataFrame) -> None:
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"Raw data is missing required columns: {missing}")
    extra = [c for c in df.columns if c not in RAW_COLUMNS]
    if extra:
        raise SchemaError(f"Raw data has unexpected columns: {extra}")


def check_no_forbidden(columns) -> None:
    offenders = [
        c
        for c in columns
        if c in FORBIDDEN_EXACT or any(s in str(c).lower() for s in FORBIDDEN_SUBSTRINGS)
    ]
    if offenders:
        raise SchemaError(
            f"Forbidden post-churn/future columns must not be used as features: {offenders}"
        )


def coerce_total_charges(series: pd.Series) -> pd.Series:
    """Blank TotalCharges (tenure 0, nothing billed yet) become NaN for imputation."""
    return pd.to_numeric(series.astype(str).str.strip().replace("", pd.NA), errors="coerce")


def map_label(series: pd.Series) -> pd.Series:
    unknown = sorted(set(series.dropna().unique()) - set(LABEL_MAP))
    if unknown:
        raise SchemaError(f"Unknown label values (expected Yes/No): {unknown}")
    return series.map(LABEL_MAP).astype(int)


def validate_inference_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a caller-supplied feature frame; extras dropped, problems rejected."""
    if df is None or len(df) == 0:
        raise SchemaError("Inference frame is empty: provide at least one customer row.")
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"Inference frame is missing feature columns: {missing}")
    check_no_forbidden(df.columns)
    out = df[FEATURE_COLUMNS].copy()
    for col in NUMERIC_FEATURES:
        coerced = pd.to_numeric(out[col], errors="coerce")
        bad = coerced.isna() & out[col].notna()
        # TotalCharges blanks are legitimate (tenure 0); other non-numeric tokens are not.
        if col != "TotalCharges" and bool(bad.any()):
            raise SchemaError(
                f"Column '{col}' has non-numeric values that cannot be scored: "
                f"{sorted(set(out.loc[bad, col].astype(str)))[:5]}"
            )
        if col == "TotalCharges":
            blanks_ok = out[col].astype(str).str.strip().eq("") | out[col].isna()
            bad_real = coerced.isna() & out[col].notna() & ~blanks_ok
            if bool(bad_real.any()):
                raise SchemaError(
                    "Column 'TotalCharges' has non-numeric, non-blank values: "
                    f"{sorted(set(out.loc[bad_real, col].astype(str)))[:5]}"
                )
        out[col] = coerced
    return out


def renamed_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Raw vendor names -> locked internal names (id / features / label)."""
    out = df.copy()
    out = out.rename(columns={"customerID": ID_COLUMN, "Churn": TARGET_COLUMN})
    return out
