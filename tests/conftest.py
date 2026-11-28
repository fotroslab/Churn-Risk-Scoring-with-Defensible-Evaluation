"""Shared fixtures. Synthetic rows below are SEEDED TEST DOUBLES for pipeline
tests only; they never stand in for real model-quality evidence."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SYNTHETIC_SEED = 7
SYNTHETIC_TAG = "synthetic-test-double"


def make_synthetic_customer_frame(n: int = 600, seed: int = SYNTHETIC_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pick = lambda pool, size=n: rng.choice(pool, size=size)  # noqa: E731
    contract = pick(["Month-to-month", "One year", "Two year"])
    internet = pick(["DSL", "Fiber optic", "No"])
    tenure = rng.integers(0, 73, size=n).astype(float)
    monthly = np.round(rng.uniform(20, 120, size=n), 2)
    total = np.round(tenure * monthly + rng.normal(0, 50, size=n), 2)
    total_str = total.astype(str)
    total_str[tenure == 0] = " "  # legitimate blanks, like the real vendor file
    churn_p = np.where(contract == "Month-to-month", 0.35, 0.10)
    churn = np.where(rng.random(n) < churn_p, "Yes", "No")
    return pd.DataFrame(
        {
            "customerID": [f"TEST-{i:05d}" for i in range(n)],
            "gender": pick(["Male", "Female"]),
            "SeniorCitizen": rng.integers(0, 2, size=n),
            "Partner": pick(["Yes", "No"]),
            "Dependents": pick(["Yes", "No"]),
            "tenure": tenure,
            "PhoneService": pick(["Yes", "No"]),
            "MultipleLines": pick(["Yes", "No", "No phone service"]),
            "InternetService": internet,
            "OnlineSecurity": pick(["Yes", "No", "No internet service"]),
            "OnlineBackup": pick(["Yes", "No", "No internet service"]),
            "DeviceProtection": pick(["Yes", "No", "No internet service"]),
            "TechSupport": pick(["Yes", "No", "No internet service"]),
            "StreamingTV": pick(["Yes", "No", "No internet service"]),
            "StreamingMovies": pick(["Yes", "No", "No internet service"]),
            "Contract": contract,
            "PaperlessBilling": pick(["Yes", "No"]),
            "PaymentMethod": pick(
                ["Electronic check", "Mailed check",
                 "Bank transfer (automatic)", "Credit card (automatic)"]
            ),
            "MonthlyCharges": monthly,
            "TotalCharges": total_str,
            "Churn": churn,
        }
    )
