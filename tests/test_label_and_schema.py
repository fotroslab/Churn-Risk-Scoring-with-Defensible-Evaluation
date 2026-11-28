"""Label gate + schema locks: strict labels, forbidden future columns, ids."""

import pandas as pd
import pytest

from src.data import build_feature_table
from src.schema import (
    FEATURE_COLUMNS,
    SchemaError,
    check_no_forbidden,
    coerce_total_charges,
    validate_inference_frame,
)

from conftest import make_synthetic_customer_frame


def test_feature_table_grain_and_types():
    df = make_synthetic_customer_frame(500)
    X, y, ids = build_feature_table(df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert set(y.unique()) <= {0, 1}
    assert ids.nunique() == len(ids) == 500
    assert X["TotalCharges"].isna().sum() > 0  # tenure-0 blanks coerced


def test_total_charges_blanks_become_nan():
    s = pd.Series(["29.85", " ", "", "108.15"])
    out = coerce_total_charges(s)
    assert out.isna().tolist() == [False, True, True, False]


def test_unknown_label_rejected():
    df = make_synthetic_customer_frame(50)
    df.loc[0, "Churn"] = "Maybe"
    with pytest.raises(SchemaError):
        build_feature_table(df)


def test_forbidden_columns_rejected():
    for bad in ("cancellation_reason", "post_churn_status", "churn_reason_future",
                "cancel_reason", "post-churn-flag"):
        with pytest.raises(SchemaError):
            check_no_forbidden(["tenure", bad])
    # The guard also fires inside inference validation.
    df = make_synthetic_customer_frame(10)
    X = df[FEATURE_COLUMNS].copy()
    X["cancellation_reason"] = "price"
    with pytest.raises(SchemaError):
        validate_inference_frame(X)


def test_duplicate_ids_rejected():
    df = make_synthetic_customer_frame(50)
    df.loc[1, "customerID"] = df.loc[0, "customerID"]
    with pytest.raises(ValueError):
        build_feature_table(df)
