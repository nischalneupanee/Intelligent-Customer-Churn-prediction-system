"""Model training, cross-validation selection, evaluation, and persistence."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    DATASET_REFERENCE_URL,
    EVALUATION_RESULTS_PATH,
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_ARTIFACTS,
    MODELS_DIR,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data_loader import load_and_validate_dataset
from src.evaluate import compute_threshold_tradeoffs, evaluate_classifier
from src.preprocessing import build_preprocessor, prepare_features_and_target, split_data

logger = logging.getLogger(__name__)


def build_model_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Construct unfitted scikit-learn Pipelines for all candidate classifiers."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numerical=True)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numerical=False)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=6,
                        min_samples_leaf=20,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numerical=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=10,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def select_best_model(cv_results: dict[str, dict[str, float]]) -> tuple[str, str]:
    """Select the best model from training cross-validation metrics.

    Prioritizes Recall and F1-score (to catch churning customers) while
    considering ROC-AUC for overall ranking quality:
        selection_score = 0.40 * F1 + 0.40 * Recall + 0.20 * ROC-AUC
    """
    best_name = ""
    best_score = -1.0
    for name, metrics in cv_results.items():
        score = (
            0.40 * metrics["cv_f1"]
            + 0.40 * metrics["cv_recall"]
            + 0.20 * metrics["cv_roc_auc"]
        )
        if score > best_score:
            best_score = score
            best_name = name

    rationale = (
        f"Selected '{best_name}' based on 5-fold Stratified Cross-Validation on the "
        f"training set using a composite score (0.40*F1 + 0.40*Recall + 0.20*ROC-AUC = "
        f"{best_score:.4f}), prioritizing Recall and F1-score for minority-class churn detection."
    )
    return best_name, rationale


def train_and_evaluate(
    dataset_path: Path = DATASET_PATH,
    models_dir: Path = MODELS_DIR,
    random_state: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
) -> dict[str, Any]:
    """Run the full training, CV model-selection, test evaluation, and persistence flow."""
    models_dir.mkdir(parents=True, exist_ok=True)

    df, validation_report = load_and_validate_dataset(filepath=dataset_path, auto_download=False)
    X, y = prepare_features_and_target(df)
    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=test_size, random_state=random_state
    )

    pipelines = build_model_pipelines(random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    cv_summary: dict[str, dict[str, float]] = {}
    test_results: dict[str, dict[str, Any]] = {}
    model_configs: dict[str, dict[str, Any]] = {}
    threshold_tradeoffs: dict[str, list[dict[str, float]]] = {}

    for name, pipeline in pipelines.items():
        logger.info("Running 5-fold CV for %s...", name)
        cv_out = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        cv_summary[name] = {
            "cv_accuracy": float(cv_out["test_accuracy"].mean()),
            "cv_precision": float(cv_out["test_precision"].mean()),
            "cv_recall": float(cv_out["test_recall"].mean()),
            "cv_f1": float(cv_out["test_f1"].mean()),
            "cv_roc_auc": float(cv_out["test_roc_auc"].mean()),
        }

        # Out-of-fold probabilities on training data for threshold tradeoff inspection
        oof_probs = cross_val_predict(
            pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        tradeoff_df = compute_threshold_tradeoffs(y_train, oof_probs)
        threshold_tradeoffs[name] = tradeoff_df.to_dict(orient="records")

        logger.info("Fitting %s on full training set (%d rows)...", name, len(X_train))
        pipeline.fit(X_train, y_train)

        clf_params = pipeline.named_steps["classifier"].get_params()
        model_configs[name] = {
            k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v))
            for k, v in clf_params.items()
        }

        test_results[name] = evaluate_classifier(pipeline, X_test, y_test, threshold=0.50)

        artifact_path = models_dir / MODEL_ARTIFACTS[name]
        joblib.dump(pipeline, artifact_path)
        logger.info("Saved %s pipeline to %s", name, artifact_path)

    selected_model, selection_rationale = select_best_model(cv_summary)

    metadata: dict[str, Any] = {
        "project_name": "Intelligent Customer Churn Prediction System",
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "test_size": test_size,
        "classification_threshold": 0.50,
        "selected_model": selected_model,
        "selection_rationale": selection_rationale,
        "dataset": {
            "source_reference": DATASET_REFERENCE_URL,
            "num_rows": validation_report["num_rows"],
            "num_train_rows": int(len(X_train)),
            "num_test_rows": int(len(X_test)),
            "churn_rate": validation_report["churn_rate"],
            "train_churn_rate": float(y_train.mean()),
            "test_churn_rate": float(y_test.mean()),
        },
        "features": {
            "numerical": NUMERICAL_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "all_features": FEATURE_COLUMNS,
        },
        "model_artifacts": MODEL_ARTIFACTS,
        "model_configs": model_configs,
    }

    evaluation_payload: dict[str, Any] = {
        "selected_model": selected_model,
        "selection_rationale": selection_rationale,
        "cv_results": cv_summary,
        "test_results": test_results,
        "threshold_tradeoffs_cv": threshold_tradeoffs,
    }

    metadata_path = models_dir / METADATA_PATH.name
    eval_path = models_dir / EVALUATION_RESULTS_PATH.name
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    eval_path.write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")

    return {
        "metadata": metadata,
        "evaluation": evaluation_payload,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    output = train_and_evaluate()
    print(f"\nSelected Model: {output['metadata']['selected_model']}")
    print(output["metadata"]["selection_rationale"])
    print("\nTest Set Evaluation:")
    for model_name, metrics in output["evaluation"]["test_results"].items():
        print(
            f"  {model_name:22s} | Acc: {metrics['accuracy']:.4f} | "
            f"Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1_score']:.4f} | AUC: {metrics['roc_auc']:.4f}"
        )
