"""Dataset acquisition, loading, and schema validation for Customer Churn Prediction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import (
    DATASET_PATH,
    DATASET_REFERENCE_URL,
    DATASET_SOURCES,
    EXPECTED_COLUMNS,
    ID_COLUMN,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    TARGET_COLUMN,
)

logger = logging.getLogger(__name__)


class DatasetValidationError(ValueError):
    """Raised when the dataset fails schema or integrity validation."""


def download_dataset(
    destination: Path = DATASET_PATH,
    sources: list[str] | None = None,
    timeout: int = 30,
) -> Path:
    """Download the genuine IBM Telco Customer Churn dataset.

    Args:
        destination: Target file path for the downloaded CSV.
        sources: Ordered list of verified public URLs to try.
        timeout: HTTP request timeout in seconds.

    Returns:
        Path to the downloaded CSV file.

    Raises:
        RuntimeError: If all download sources fail, with manual instructions.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        logger.info("Dataset already exists at %s", destination)
        return destination

    urls = sources or DATASET_SOURCES
    errors: list[str] = []

    for url in urls:
        try:
            logger.info("Attempting dataset download from %s", url)
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            if len(response.content) < 1000:
                raise ValueError("Downloaded response is unexpectedly small.")
            destination.write_bytes(response.content)
            logger.info("Successfully downloaded dataset to %s", destination)
            return destination
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url}: {exc}")
            logger.warning("Failed to download from %s: %s", url, exc)

    manual_instructions = (
        f"Unable to automatically download the Telco Customer Churn dataset.\n"
        f"Errors encountered:\n  - " + "\n  - ".join(errors) + "\n\n"
        f"Manual Download Instructions:\n"
        f"1. Visit {DATASET_REFERENCE_URL} (or the official IBM sample repo).\n"
        f"2. Download 'WA_Fn-UseC_-Telco-Customer-Churn.csv'.\n"
        f"3. Place the file at: {destination}\n"
    )
    raise RuntimeError(manual_instructions)


def load_raw_dataset(filepath: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV file.

    Args:
        filepath: Path to the CSV file.

    Returns:
        Raw pandas DataFrame.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
    """
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found at {filepath}. "
            f"Run `python -m src.data_loader` or place the CSV at {filepath}."
        )
    return pd.read_csv(filepath)


def validate_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Validate dataset schema, target values, duplicates, and missingness.

    Args:
        df: Raw DataFrame loaded from the Telco Customer Churn CSV.

    Returns:
        Dictionary containing validation and data quality summary statistics.

    Raises:
        DatasetValidationError: If required columns or target labels are invalid.
    """
    if df.empty:
        raise DatasetValidationError("Dataset is empty.")

    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DatasetValidationError(
            f"Dataset is missing expected columns: {missing_cols}"
        )

    target_values = set(df[TARGET_COLUMN].dropna().unique())
    expected_targets = {POSITIVE_LABEL, NEGATIVE_LABEL}
    if not target_values.issubset(expected_targets) or len(target_values) < 2:
        raise DatasetValidationError(
            f"Target column '{TARGET_COLUMN}' must contain '{POSITIVE_LABEL}' and "
            f"'{NEGATIVE_LABEL}', found: {sorted(target_values)}"
        )

    # Check whitespace-only strings in TotalCharges before numeric conversion
    total_charges_raw = df["TotalCharges"].astype(str)
    whitespace_total_charges = int(total_charges_raw.str.strip().eq("").sum())

    total_charges_numeric = pd.to_numeric(df["TotalCharges"], errors="coerce")
    nan_total_charges = int(total_charges_numeric.isna().sum())

    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df[ID_COLUMN].duplicated().sum())

    class_counts = df[TARGET_COLUMN].value_counts().to_dict()
    total_rows = len(df)
    churn_count = int(class_counts.get(POSITIVE_LABEL, 0))
    retained_count = int(class_counts.get(NEGATIVE_LABEL, 0))
    churn_rate = churn_count / total_rows if total_rows > 0 else 0.0

    return {
        "num_rows": total_rows,
        "num_columns": len(df.columns),
        "columns": list(df.columns),
        "duplicate_rows": duplicate_rows,
        "duplicate_customer_ids": duplicate_ids,
        "missing_values_per_column": df.isna().sum().to_dict(),
        "whitespace_total_charges": whitespace_total_charges,
        "nan_total_charges_after_coercion": nan_total_charges,
        "class_distribution": class_counts,
        "churn_count": churn_count,
        "retained_count": retained_count,
        "churn_rate": churn_rate,
    }


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply basic schema-level cleaning without fitting any data-dependent transforms.

    - Strips whitespace in string columns.
    - Converts `TotalCharges` to numeric float (coercing blank strings to NaN).
    - Normalizes `SeniorCitizen` (0/1 -> 'No'/'Yes') for consistent categorical handling.
    - Drops exact duplicate rows if any exist.

    Args:
        df: Raw DataFrame.

    Returns:
        Cleaned DataFrame ready for EDA or train/test splitting.
    """
    cleaned = df.copy()

    # Coerce TotalCharges from object/whitespace to numeric float
    cleaned["TotalCharges"] = pd.to_numeric(
        cleaned["TotalCharges"].astype(str).str.strip().replace("", pd.NA),
        errors="coerce",
    )

    # Normalize SeniorCitizen 0/1 to No/Yes for consistent categorical representation
    if "SeniorCitizen" in cleaned.columns:
        cleaned["SeniorCitizen"] = (
            cleaned["SeniorCitizen"]
            .replace({0: "No", 1: "Yes", "0": "No", "1": "Yes"})
            .astype(str)
        )

    # Drop exact duplicate rows if present
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def load_and_validate_dataset(
    filepath: Path = DATASET_PATH,
    auto_download: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, validate, and apply schema-level cleaning to the dataset.

    Args:
        filepath: Path to the CSV file.
        auto_download: Whether to attempt download if the file is missing.

    Returns:
        Tuple of (cleaned DataFrame, validation report dictionary).
    """
    if not filepath.exists() and auto_download:
        download_dataset(destination=filepath)

    raw_df = load_raw_dataset(filepath)
    report = validate_dataset(raw_df)
    cleaned_df = clean_dataset(raw_df)
    return cleaned_df, report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    df_clean, validation_report = load_and_validate_dataset(auto_download=True)
    print(f"Dataset loaded successfully: {df_clean.shape[0]} rows, {df_clean.shape[1]} columns")
    print(f"Churn rate: {validation_report['churn_rate']:.2%}")
    print(f"Whitespace/NaN TotalCharges: {validation_report['nan_total_charges_after_coercion']}")
    print(f"Duplicate rows: {validation_report['duplicate_rows']}")
