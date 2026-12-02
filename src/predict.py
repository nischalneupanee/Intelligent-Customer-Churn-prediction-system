"""Model loading, input validation, and customer churn inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import (
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_ARTIFACTS,
    MODELS_DIR,
    NUMERICAL_FEATURES,
)
from src.preprocessing import get_transformed_feature_names


class InputValidationError(ValueError):
    """Raised when customer prediction input fails validation."""


def load_metadata(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Load persisted model metadata JSON."""
    path = models_dir / METADATA_PATH.name
    if not path.exists():
        raise FileNotFoundError(
            f"Metadata file not found at {path}. Train models first with `python -m src.train`."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_model_pipeline(
    model_name: str | None = None,
    models_dir: Path = MODELS_DIR,
) -> tuple[Pipeline, str, dict[str, Any]]:
    """Load a persisted scikit-learn Pipeline independently without retraining.

    Args:
        model_name: Name of the model to load; defaults to the selected best model.
        models_dir: Directory containing saved model artifacts.

    Returns:
        Tuple of (fitted Pipeline, resolved model_name, metadata dict).
    """
    metadata = load_metadata(models_dir=models_dir)
    resolved_name = model_name or metadata["selected_model"]
    if resolved_name not in MODEL_ARTIFACTS:
        raise ValueError(
            f"Unknown model '{resolved_name}'. Available: {list(MODEL_ARTIFACTS.keys())}"
        )

    artifact_path = models_dir / MODEL_ARTIFACTS[resolved_name]
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {artifact_path}. Train models first with `python -m src.train`."
        )

    pipeline: Pipeline = joblib.load(artifact_path)
    return pipeline, resolved_name, metadata


def validate_customer_input(customer_data: dict[str, Any]) -> pd.DataFrame:
    """Validate and normalize a single customer input dictionary into a DataFrame.

    Args:
        customer_data: Mapping of feature names to customer attribute values.

    Returns:
        Single-row DataFrame ordered by FEATURE_COLUMNS.

    Raises:
        InputValidationError: If required fields are missing or numeric values are invalid.
    """
    missing = [col for col in FEATURE_COLUMNS if col not in customer_data]
    if missing:
        raise InputValidationError(f"Missing required customer fields: {missing}")

    normalized = dict(customer_data)

    # Normalize SeniorCitizen if passed as 0/1
    sc_val = normalized["SeniorCitizen"]
    if sc_val in (0, "0", False):
        normalized["SeniorCitizen"] = "No"
    elif sc_val in (1, "1", True):
        normalized["SeniorCitizen"] = "Yes"

    for num_col in NUMERICAL_FEATURES:
        val = normalized[num_col]
        try:
            numeric_val = float(val)
        except (TypeError, ValueError) as exc:
            raise InputValidationError(
                f"Field '{num_col}' must be numeric, got {val!r}."
            ) from exc
        if np.isnan(numeric_val) or numeric_val < 0:
            raise InputValidationError(
                f"Field '{num_col}' must be a non-negative number, got {numeric_val}."
            )
        normalized[num_col] = numeric_val

    row = {col: normalized[col] for col in FEATURE_COLUMNS}
    return pd.DataFrame([row])


def _extract_local_contributions(
    pipeline: Pipeline,
    input_df: pd.DataFrame,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Estimate model-supported feature contributions for a single prediction.

    For Logistic Regression, computes exact log-odds contributions (x_i * coef_i)
    for active transformed features. For tree-based models, reports the top
    global feature importances matched to the customer's active feature values.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    transformed = preprocessor.transform(input_df)[0]
    feature_names = get_transformed_feature_names(preprocessor)

    contributions: list[dict[str, Any]] = []

    if hasattr(classifier, "coef_"):
        coefs = classifier.coef_[0]
        raw_contribs = transformed * coefs
        # Focus on active or numerical features
        candidates = []
        for name, val, coef, contrib in zip(
            feature_names, transformed, coefs, raw_contribs
        ):
            if val != 0:
                candidates.append(
                    {
                        "feature": name,
                        "contribution": float(contrib),
                        "direction": "Increases Churn Risk"
                        if contrib > 0
                        else "Supports Retention",
                        "method": "Log-odds contribution (x * coef)",
                    }
                )
        candidates.sort(key=lambda item: abs(item["contribution"]), reverse=True)
        contributions = candidates[:top_n]
    elif hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        candidates = []
        for name, val, imp in zip(feature_names, transformed, importances):
            if val != 0 and imp > 0:
                candidates.append(
                    {
                        "feature": name,
                        "contribution": float(imp),
                        "direction": "High-importance active feature",
                        "method": "Global impurity-based feature importance",
                    }
                )
        candidates.sort(key=lambda item: item["contribution"], reverse=True)
        contributions = candidates[:top_n]

    return contributions


def predict_churn(
    customer_data: dict[str, Any],
    model_name: str | None = None,
    models_dir: Path = MODELS_DIR,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Predict customer churn outcome and probability using a saved pipeline.

    Args:
        customer_data: Dictionary of customer attributes.
        model_name: Optional model override; defaults to selected model.
        models_dir: Directory containing saved model artifacts.
        threshold: Optional classification threshold override.

    Returns:
        Dictionary with prediction label, probabilities, risk tier, and factors.
    """
    input_df = validate_customer_input(customer_data)
    pipeline, resolved_name, metadata = load_model_pipeline(
        model_name=model_name, models_dir=models_dir
    )
    resolved_threshold = (
        float(threshold)
        if threshold is not None
        else float(metadata.get("classification_threshold", 0.50))
    )

    proba = pipeline.predict_proba(input_df)[0]
    retention_prob = float(proba[0])
    churn_prob = float(proba[1])
    predicted_churn = churn_prob >= resolved_threshold

    if churn_prob >= 0.70:
        risk_level = "High Risk"
    elif churn_prob >= 0.40:
        risk_level = "Moderate Risk"
    else:
        risk_level = "Low Risk"

    factors = _extract_local_contributions(pipeline, input_df, top_n=5)

    return {
        "prediction": "Yes" if predicted_churn else "No",
        "prediction_label": "Likely to Churn" if predicted_churn else "Likely to Retain",
        "churn_probability": churn_prob,
        "retention_probability": retention_prob,
        "threshold": resolved_threshold,
        "risk_level": risk_level,
        "selected_model": resolved_name,
        "top_contributing_factors": factors,
    }
