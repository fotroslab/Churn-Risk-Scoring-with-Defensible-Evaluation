"""Data loading, quality audit, and feature-table construction (static benchmark)."""

import pandas as pd

from .config import ID_COLUMN, TARGET_COLUMN
from .schema import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    check_no_forbidden,
    coerce_total_charges,
    map_label,
    renamed_frame,
    validate_raw_columns,
)


def load_raw(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    # Restore true numeric dtypes where the vendor file stores numbers as text.
    for col in ("SeniorCitizen", "tenure", "MonthlyCharges"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    validate_raw_columns(df)
    return df


def audit_raw(df: pd.DataFrame) -> dict:
    total = coerce_total_charges(df["TotalCharges"])
    blanks = int((df["TotalCharges"].astype(str).str.strip() == "").sum())
    audit = {
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "duplicate_ids": int(df["customerID"].duplicated().sum()),
        "label_counts": {k: int(v) for k, v in df["Churn"].value_counts(dropna=False).items()},
        "prevalence": float((df["Churn"] == "Yes").mean()),
        "total_charges_blank": blanks,
        "total_charges_nan_after_coerce": int(total.isna().sum()),
        "tenure_zero": int((df["tenure"] == 0).sum()),
        "negative_tenure": int((df["tenure"] < 0).sum()),
        "negative_monthly": int((df["MonthlyCharges"] < 0).sum()),
        "negative_total": int((total.dropna() < 0).sum()),
        "forbidden_columns_present": [],
    }
    audit["numeric_ranges"] = {
        "tenure": [float(df["tenure"].min()), float(df["tenure"].max())],
        "MonthlyCharges": [float(df["MonthlyCharges"].min()), float(df["MonthlyCharges"].max())],
        "TotalCharges": [float(total.min()), float(total.max())],
    }
    audit["categorical_levels"] = {
        col: sorted(df[col].dropna().unique().tolist()) for col in CATEGORICAL_FEATURES
    }
    return audit


def build_feature_table(df: pd.DataFrame):
    """Return (X, y, ids): pre-cutoff features, binary label, opaque customer ids."""
    validate_raw_columns(df)
    check_no_forbidden(df.columns)
    if int(df["customerID"].duplicated().sum()) != 0:
        raise ValueError("Duplicate customerID values violate the one-row-per-customer grain.")
    frame = renamed_frame(df)
    frame["TotalCharges"] = coerce_total_charges(frame["TotalCharges"])
    frame[TARGET_COLUMN] = map_label(frame[TARGET_COLUMN])
    ids = frame[ID_COLUMN].astype(str)
    X = frame[FEATURE_COLUMNS].copy()
    y = frame[TARGET_COLUMN].copy()
    return X, y, ids
