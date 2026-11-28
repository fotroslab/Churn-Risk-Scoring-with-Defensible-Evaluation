"""Central configuration: paths, seeds, splits, model budgets, review capacity."""

from pathlib import Path

PROJECT_ID = "r03-churn-defensible-evaluation"
RANDOM_STATE = 42

# Static-benchmark split fractions of the full snapshot (stratified, customer-disjoint).
TEST_FRACTION = 0.20
DEV_FRACTION = 0.20  # train keeps the remaining 0.60

TARGET_COLUMN = "churn_label"
ID_COLUMN = "customer_id"
LABEL_MAP = {"Yes": 1, "No": 0}

# Illustrative analyst-review capacity (customers). Demonstrative, not a real team size.
REVIEW_CAPACITY_K = 300
THRESHOLD_POLICY = "max_f1_on_development"
N_CALIBRATION_BINS = 10

LR_PARAMS = {"C": 1.0, "max_iter": 1000}
GBM_PARAMS = {
    "max_iter": 150,
    "learning_rate": 0.06,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "random_state": RANDOM_STATE,
}
CALIBRATION_METHOD = "sigmoid"  # Platt scaling, fit on development only


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def raw_data_path() -> Path:
    return project_root() / "data" / "raw" / "Telco-Customer-Churn.csv"


def processed_dir() -> Path:
    return project_root() / "data" / "processed"


def artifacts_dir() -> Path:
    return project_root() / "artifacts"


def figures_dir() -> Path:
    return artifacts_dir() / "figures"


def docs_dir() -> Path:
    return project_root() / "docs"
