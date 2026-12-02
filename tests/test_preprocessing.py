"""Tests for preprocessing, feature/target separation, and stratified splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN
from src.data_loader import clean_dataset
from src.preprocessing import (
    build_preprocessor,
    get_transformed_feature_names,
    prepare_features_and_target,
    split_data,
)


def test_prepare_features_removes_id_and_target(sample_raw_df: pd.DataFrame) -> None:
    cleaned = clean_dataset(sample_raw_df)
    X, y = prepare_features_and_target(cleaned)
    assert ID_COLUMN not in X.columns
    assert TARGET_COLUMN not in X.columns
    assert list(X.columns) == FEATURE_COLUMNS
    assert set(y.unique()).issubset({0, 1})


def test_stratified_split_preserves_proportions(sample_raw_df: pd.DataFrame) -> None:
    cleaned = clean_dataset(sample_raw_df)
    X, y = prepare_features_and_target(cleaned)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.25, random_state=42)

    assert len(X_train) == 30
    assert len(X_test) == 10
    assert abs(y_train.mean() - y_test.mean()) < 0.08


def test_preprocessor_handles_missing_and_encodes_categories(
    sample_raw_df: pd.DataFrame,
) -> None:
    cleaned = clean_dataset(sample_raw_df)
    X, y = prepare_features_and_target(cleaned)
    X_train, X_test, _, _ = split_data(X, y, test_size=0.25, random_state=42)

    preprocessor = build_preprocessor(scale_numerical=True)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()
    assert X_train_t.shape[1] == X_test_t.shape[1]
    feature_names = get_transformed_feature_names(preprocessor)
    assert len(feature_names) == X_train_t.shape[1]
