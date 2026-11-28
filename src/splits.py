"""Stratified, customer-disjoint splits for the static benchmark."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DEV_FRACTION, RANDOM_STATE, TEST_FRACTION


def make_stratified_splits(ids: pd.Series, y: pd.Series) -> dict:
    """60/20/20 train/development/test split. One row per customer, so row splits
    are customer splits; disjointness is asserted, not assumed."""
    ids = ids.reset_index(drop=True).astype(str)
    y = y.reset_index(drop=True).astype(int)
    if ids.duplicated().any():
        raise ValueError("Customer ids must be unique before splitting.")

    idx = np.arange(len(ids))
    train_dev_idx, test_idx = train_test_split(
        idx, test_size=TEST_FRACTION, random_state=RANDOM_STATE, stratify=y
    )
    dev_rel = DEV_FRACTION / (1.0 - TEST_FRACTION)
    train_idx, dev_idx = train_test_split(
        train_dev_idx,
        test_size=dev_rel,
        random_state=RANDOM_STATE,
        stratify=y.iloc[train_dev_idx],
    )
    splits = {"train": train_idx, "development": dev_idx, "test": test_idx}
    manifest = {
        "method": "stratified_shuffle_split",
        "random_state": RANDOM_STATE,
        "fractions": {"train": 0.60, "development": DEV_FRACTION, "test": TEST_FRACTION},
        "label": "churn_label (1 = Yes, 0 = No)",
        "temporal_validity": False,
        "note": "Cross-sectional snapshot: static benchmark. No time-based claims.",
        "splits": {},
    }
    for name, part in splits.items():
        part_ids = ids.iloc[part]
        part_y = y.iloc[part]
        manifest["splits"][name] = {
            "n": int(len(part)),
            "positives": int(part_y.sum()),
            "prevalence": float(part_y.mean()),
        }
    # Disjointness + full coverage, verified.
    all_ids = pd.concat([ids.iloc[p] for p in splits.values()])
    manifest["customer_overlap_between_splits"] = bool(all_ids.duplicated().any())
    manifest["coverage_rows"] = int(len(all_ids))
    manifest["coverage_unique"] = int(all_ids.nunique())
    if manifest["customer_overlap_between_splits"]:
        raise ValueError("Customer overlap detected between splits.")
    if manifest["coverage_unique"] != len(ids):
        raise ValueError("Split coverage does not match the input population.")
    return {"splits": splits, "manifest": manifest}
