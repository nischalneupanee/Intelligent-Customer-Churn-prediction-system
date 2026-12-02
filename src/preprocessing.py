"""Reproducible preprocessing and data-splitting pipeline for Customer Churn Prediction."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    ID_COLUMN,
    NUMERICAL_FEATURES,
    POSITIVE_LABEL,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def prepare_features_and_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictive features and binary-encoded target variable.

    Drops the identifier column (`customerID`) and target column (`Churn`) from
    features to prevent identifier memorization and target leakage.

    Args:
        df: Cleaned DataFrame containing Telco customer records.

    Returns:
        Tuple of (features DataFrame X, binary target Series y where 1 = Yes).
    """
    drop_cols = [col for col in (ID_COLUMN, TARGET_COLUMN) if col in df.columns]
    X = df.drop(columns=drop_cols)[FEATURE_COLUMNS].copy()
    y = (df[TARGET_COLUMN] == POSITIVE_LABEL).astype(int)
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified train/test split to preserve churn class proportions.

    Args:
        X: Feature DataFrame.
        y: Binary target Series.
        test_size: Fraction of data reserved for testing.
        random_state: Reproducible random seed.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_preprocessor(scale_numerical: bool = True) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for numerical and categorical features.

    All transformations are fit exclusively on training data inside a Pipeline.

    Args:
        scale_numerical: Whether to apply StandardScaler to numerical features.

    Returns:
        Unfitted scikit-learn ColumnTransformer.
    """
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numerical:
        num_steps.append(("scaler", StandardScaler()))

    numerical_pipeline = Pipeline(steps=num_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract output feature names from a fitted ColumnTransformer."""
    return list(preprocessor.get_feature_names_out())
