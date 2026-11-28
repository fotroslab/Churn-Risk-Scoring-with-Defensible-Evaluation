"""Pipelines: leakage-safe preprocessing, LR baseline, one limited GBM + calibration."""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CALIBRATION_METHOD, GBM_PARAMS, LR_PARAMS
from .schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_lr_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("pre", build_preprocessor()),
            ("clf", LogisticRegression(**LR_PARAMS)),
        ]
    )


def build_gbm_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("pre", build_preprocessor()),
            ("clf", HistGradientBoostingClassifier(**GBM_PARAMS)),
        ]
    )


def fit_calibrated_on_development(fitted_pipeline: Pipeline, X_dev, y_dev):
    """Sigmoid (Platt) calibration on development only; base pipeline stays frozen.

    The base pipeline (including its train-fit preprocessing) is NEVER refit:
    FrozenEstimator blocks fitting, so only the probability mapping is learned,
    via 5-fold cross-validated predictions over the development split.
    """
    calibrator = CalibratedClassifierCV(
        estimator=FrozenEstimator(fitted_pipeline), method=CALIBRATION_METHOD
    )
    return calibrator.fit(X_dev, y_dev)
