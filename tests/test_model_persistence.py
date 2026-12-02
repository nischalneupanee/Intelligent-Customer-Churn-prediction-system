"""Tests for model persistence, independent loading, and prediction consistency."""

from __future__ import annotations

from pathlib import Path

from src.predict import load_model_pipeline, predict_churn, validate_customer_input
from src.train import train_and_evaluate


def test_model_save_load_and_prediction_consistency(
    sample_csv_path: Path,
    tmp_path: Path,
    sample_customer_dict: dict,
) -> None:
    models_dir = tmp_path / "models"
    train_and_evaluate(dataset_path=sample_csv_path, models_dir=models_dir, test_size=0.25)

    input_df = validate_customer_input(sample_customer_dict)

    for model_name in ("Logistic Regression", "Decision Tree", "Random Forest"):
        pipeline, resolved_name, metadata = load_model_pipeline(
            model_name=model_name, models_dir=models_dir
        )
        assert resolved_name == model_name
        assert "training_date_utc" in metadata

        direct_prob = float(pipeline.predict_proba(input_df)[0, 1])
        pred_result = predict_churn(
            sample_customer_dict, model_name=model_name, models_dir=models_dir
        )
        assert abs(direct_prob - pred_result["churn_probability"]) < 1e-9


def test_streamlit_app_module_imports_cleanly() -> None:
    """Verify app.py imports without syntax or missing-module errors."""
    import app  # noqa: F401
