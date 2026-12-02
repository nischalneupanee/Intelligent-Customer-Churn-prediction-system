"""Tests for customer churn prediction and input validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.predict import InputValidationError, predict_churn, validate_customer_input
from src.train import train_and_evaluate


def test_validate_customer_input_missing_field(sample_customer_dict: dict) -> None:
    incomplete = dict(sample_customer_dict)
    del incomplete["Contract"]
    with pytest.raises(InputValidationError, match="Missing required"):
        validate_customer_input(incomplete)


def test_validate_customer_input_negative_charges(sample_customer_dict: dict) -> None:
    invalid = dict(sample_customer_dict)
    invalid["MonthlyCharges"] = -10.0
    with pytest.raises(InputValidationError, match="non-negative"):
        validate_customer_input(invalid)


def test_validate_customer_input_normalizes_senior_citizen(
    sample_customer_dict: dict,
) -> None:
    numeric_sc = dict(sample_customer_dict)
    numeric_sc["SeniorCitizen"] = 1
    df = validate_customer_input(numeric_sc)
    assert df.loc[0, "SeniorCitizen"] == "Yes"


def test_predict_churn_returns_valid_probabilities(
    sample_csv_path: Path,
    tmp_path: Path,
    sample_customer_dict: dict,
) -> None:
    models_dir = tmp_path / "models"
    train_and_evaluate(dataset_path=sample_csv_path, models_dir=models_dir, test_size=0.25)

    result = predict_churn(sample_customer_dict, models_dir=models_dir)
    assert result["prediction"] in {"Yes", "No"}
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert 0.0 <= result["retention_probability"] <= 1.0
    assert abs((result["churn_probability"] + result["retention_probability"]) - 1.0) < 1e-6
    assert result["risk_level"] in {"Low Risk", "Moderate Risk", "High Risk"}
