"""Model interpretability: feature importance, coefficients, and evaluation loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import EVALUATION_RESULTS_PATH, MODELS_DIR
from src.predict import load_model_pipeline
from src.preprocessing import get_transformed_feature_names


def load_evaluation_results(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Load persisted CV and test-set evaluation results JSON."""
    path = models_dir / EVALUATION_RESULTS_PATH.name
    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation results not found at {path}. Run `python -m src.train` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def get_feature_importance_df(
    pipeline: Pipeline,
    top_n: int = 15,
) -> pd.DataFrame:
    """Extract feature importance or absolute coefficients from a fitted pipeline.

    Supports both tree-based models (`feature_importances_`) and linear models (`coef_`).
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = get_transformed_feature_names(preprocessor)

    if hasattr(classifier, "feature_importances_"):
        df = pd.DataFrame(
            {
                "Feature": feature_names,
                "Importance": classifier.feature_importances_,
                "Direction": "Non-linear split importance",
            }
        )
        return df.sort_values(by="Importance", ascending=False).head(top_n).reset_index(drop=True)

    if hasattr(classifier, "coef_"):
        coefs = classifier.coef_[0]
        df = pd.DataFrame(
            {
                "Feature": feature_names,
                "Coefficient": coefs,
                "Importance": abs(coefs),
                "Direction": [
                    "Increases Churn Odds (+)" if c > 0 else "Decreases Churn Odds (-)"
                    for c in coefs
                ],
            }
        )
        return df.sort_values(by="Importance", ascending=False).head(top_n).reset_index(drop=True)

    raise ValueError("Classifier does not expose feature_importances_ or coef_.")


def get_all_models_feature_insights(
    models_dir: Path = MODELS_DIR,
    top_n: int = 12,
) -> dict[str, pd.DataFrame]:
    """Load all saved models and extract their top feature importances / coefficients."""
    insights: dict[str, pd.DataFrame] = {}
    for model_name in ("Logistic Regression", "Decision Tree", "Random Forest"):
        pipeline, _, _ = load_model_pipeline(model_name=model_name, models_dir=models_dir)
        insights[model_name] = get_feature_importance_df(pipeline, top_n=top_n)
    return insights
