"""Shared pytest fixtures for Customer Churn Prediction unit and integration tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture()
def sample_raw_df() -> pd.DataFrame:
    """Create a deterministic 40-row Telco-schema fixture with edge cases."""
    rows = []
    for i in range(40):
        is_churn = i % 3 == 0  # ~33% churn
        rows.append(
            {
                "customerID": f"CUST-{1000 + i}",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": 1 if i % 4 == 0 else 0,
                "Partner": "Yes" if i % 2 == 0 else "No",
                "Dependents": "No" if is_churn else "Yes",
                "tenure": 2 + (i % 60) if not is_churn else 1 + (i % 10),
                "PhoneService": "Yes",
                "MultipleLines": "Yes" if i % 3 == 0 else "No",
                "InternetService": "Fiber optic" if is_churn else "DSL",
                "OnlineSecurity": "No" if is_churn else "Yes",
                "OnlineBackup": "No" if i % 2 == 0 else "Yes",
                "DeviceProtection": "No" if is_churn else "Yes",
                "TechSupport": "No" if is_churn else "Yes",
                "StreamingTV": "Yes" if i % 2 == 0 else "No",
                "StreamingMovies": "No" if i % 3 == 0 else "Yes",
                "Contract": "Month-to-month" if is_churn else "Two year",
                "PaperlessBilling": "Yes" if is_churn else "No",
                "PaymentMethod": "Electronic check" if is_churn else "Credit card (automatic)",
                "MonthlyCharges": 85.5 if is_churn else 45.0 + (i % 20),
                # Include a whitespace TotalCharges edge case on row 0
                "TotalCharges": " " if i == 0 else f"{(2 + i) * 55.0:.2f}",
                "Churn": "Yes" if is_churn else "No",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture()
def sample_csv_path(tmp_path: Path, sample_raw_df: pd.DataFrame) -> Path:
    """Write the sample raw DataFrame to a temporary CSV file."""
    csv_path = tmp_path / "sample_telco.csv"
    sample_raw_df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture()
def sample_customer_dict() -> dict:
    """Valid single customer input dictionary for prediction tests."""
    return {
        "gender": "Female",
        "SeniorCitizen": "No",
        "Partner": "No",
        "Dependents": "No",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "tenure": 3,
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 84.5,
        "TotalCharges": 253.5,
    }
