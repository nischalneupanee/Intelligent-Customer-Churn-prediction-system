"""Tests for dataset loading, validation, and schema cleaning."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_loader import (
    DatasetValidationError,
    clean_dataset,
    load_and_validate_dataset,
    validate_dataset,
)


def test_validate_dataset_success(sample_raw_df: pd.DataFrame) -> None:
    report = validate_dataset(sample_raw_df)
    assert report["num_rows"] == 40
    assert report["num_columns"] == 21
    assert report["whitespace_total_charges"] == 1
    assert report["nan_total_charges_after_coercion"] == 1
    assert report["duplicate_rows"] == 0


def test_validate_dataset_missing_column(sample_raw_df: pd.DataFrame) -> None:
    broken = sample_raw_df.drop(columns=["Contract"])
    with pytest.raises(DatasetValidationError, match="missing expected columns"):
        validate_dataset(broken)


def test_validate_dataset_invalid_target(sample_raw_df: pd.DataFrame) -> None:
    broken = sample_raw_df.copy()
    broken["Churn"] = "Maybe"
    with pytest.raises(DatasetValidationError, match="Target column"):
        validate_dataset(broken)


def test_clean_dataset_coerces_total_charges_and_senior_citizen(
    sample_raw_df: pd.DataFrame,
) -> None:
    cleaned = clean_dataset(sample_raw_df)
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert pd.isna(cleaned.loc[0, "TotalCharges"])
    assert set(cleaned["SeniorCitizen"].unique()).issubset({"Yes", "No"})


def test_load_and_validate_dataset_from_csv(sample_csv_path) -> None:
    df, report = load_and_validate_dataset(filepath=sample_csv_path, auto_download=False)
    assert len(df) == 40
    assert report["churn_count"] > 0
    assert report["retained_count"] > 0
