"""Leakage controls: fit-on-train-only preprocessing + frozen calibration base."""

import numpy as np
import pandas as pd

from src.data import build_feature_table
from src.inference import predict_frame
from src.models import build_lr_pipeline, build_preprocessor, fit_calibrated_on_development
from src.schema import FEATURE_COLUMNS, SchemaError, validate_inference_frame

from conftest import make_synthetic_customer_frame


def _train_dev(n_train=400, n_dev=150, seed=11):
    df = make_synthetic_customer_frame(n_train + n_dev, seed=seed)
    X, y, _ = build_feature_table(df)
    return (X.iloc[:n_train].reset_index(drop=True), y.iloc[:n_train].reset_index(drop=True),
            X.iloc[n_train:].reset_index(drop=True), y.iloc[n_train:].reset_index(drop=True))


def test_imputer_uses_train_only_statistics():
    Xtr, ytr, Xdev, _ = _train_dev()
    Xdev_shifted = Xdev.copy()
    Xdev_shifted["TotalCharges"] = Xdev_shifted["TotalCharges"].fillna(0) + 50000.0
    pre = build_preprocessor().fit(Xtr)
    num_imputer = pre.transformers_[0][1].named_steps["impute"]
    train_median = float(np.nanmedian(Xtr["TotalCharges"].to_numpy(dtype=float)))
    combined = pd.concat([Xtr["TotalCharges"], Xdev_shifted["TotalCharges"]])
    combined_median = float(np.nanmedian(combined.to_numpy(dtype=float)))
    assert combined_median != train_median  # the trap is real
    total_idx = list(pre.transformers_[0][2]).index("TotalCharges")
    assert float(num_imputer.statistics_[total_idx]) == train_median
    out = pre.transform(Xdev_shifted)  # transform must not refit or fail
    assert out.shape[0] == len(Xdev_shifted)


def test_unseen_category_handled_without_leakage_or_crash():
    Xtr, ytr, Xdev, _ = _train_dev()
    Xdev_new = Xdev.copy()
    Xdev_new.loc[0, "Contract"] = "Lifetime deal (unseen)"
    pipe = build_lr_pipeline().fit(Xtr, ytr)
    proba = pipe.predict_proba(Xdev_new)
    assert proba.shape == (len(Xdev_new), 2)
    cats = pipe.named_steps["pre"].transformers_[1][1] \
        .named_steps["onehot"].categories_
    flat = [c for col in cats for c in col]
    assert "Lifetime deal (unseen)" not in flat


def test_calibration_does_not_refit_base_pipeline():
    Xtr, ytr, Xdev, ydev = _train_dev()
    base = build_lr_pipeline().fit(Xtr, ytr)
    coef_before = base.named_steps["clf"].coef_.copy()
    stats_before = base.named_steps["pre"].transformers_[0][1] \
        .named_steps["impute"].statistics_.copy()
    calibrated = fit_calibrated_on_development(base, Xdev, ydev)
    assert np.array_equal(base.named_steps["clf"].coef_, coef_before)
    stats_after = base.named_steps["pre"].transformers_[0][1] \
        .named_steps["impute"].statistics_
    assert np.array_equal(stats_after, stats_before)
    assert calibrated.predict_proba(Xdev).shape == (len(Xdev), 2)


def test_inference_schema_and_incomplete_record():
    Xtr, ytr, Xdev, _ = _train_dev()
    lr = build_lr_pipeline().fit(Xtr, ytr)
    bundle = {"lr": lr, "gbm": lr, "prevalence": float(ytr.mean()),
              "threshold": 0.5, "feature_columns": FEATURE_COLUMNS}
    preds = predict_frame(bundle, Xdev.head(3))
    assert bool(((preds["p_gbm"] >= 0) & (preds["p_gbm"] <= 1)).all())

    incomplete = Xdev.head(1).copy()
    incomplete.loc[:, ["TotalCharges", "MonthlyCharges"]] = np.nan
    p = predict_frame(bundle, incomplete)
    assert bool(0.0 <= p["p_gbm"].iloc[0] <= 1.0)

    for bad in (Xdev.head(0), Xdev.drop(columns=["tenure"])):
        try:
            validate_inference_frame(bad)
        except SchemaError:
            continue
        raise AssertionError("invalid frame was not rejected")
    bad_type = Xdev.head(1).copy()
    bad_type.loc[:, "tenure"] = "not-a-number"
    try:
        validate_inference_frame(bad_type)
    except SchemaError:
        pass
    else:
        raise AssertionError("non-numeric tenure was not rejected")
