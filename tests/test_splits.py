"""Split integrity: sizes, stratification, disjointness, determinism."""

import pandas as pd
import pytest

from src.data import build_feature_table
from src.splits import make_stratified_splits

from conftest import make_synthetic_customer_frame


def test_split_sizes_stratified_and_disjoint():
    df = make_synthetic_customer_frame(1000)
    _, y, ids = build_feature_table(df)
    res = make_stratified_splits(ids, y)
    parts = res["splits"]
    assert len(parts["train"]) == 600
    assert len(parts["development"]) == 200
    assert len(parts["test"]) == 200
    seen = set()
    for name, idx in parts.items():
        part_ids = set(ids.iloc[idx])
        assert not (part_ids & seen), f"overlap in {name}"
        seen |= part_ids
        prev = res["manifest"]["splits"][name]["prevalence"]
        assert abs(prev - float(y.mean())) < 0.03
    assert res["manifest"]["customer_overlap_between_splits"] is False
    assert res["manifest"]["coverage_unique"] == 1000


def test_split_deterministic_same_seed():
    df = make_synthetic_customer_frame(400)
    _, y, ids = build_feature_table(df)
    a = make_stratified_splits(ids, y)["manifest"]
    b = make_stratified_splits(ids, y)["manifest"]
    assert a == b


def test_split_rejects_duplicate_ids():
    df = make_synthetic_customer_frame(100)
    _, y, ids = build_feature_table(df)
    ids = ids.copy()
    ids.iloc[5] = ids.iloc[0]
    with pytest.raises(ValueError):
        make_stratified_splits(ids, y)
