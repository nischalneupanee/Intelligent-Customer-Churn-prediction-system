"""Tests for model training pipeline and classification evaluation."""

from __future__ import annotations

from pathlib import Path

from src.train import build_model_pipelines, train_and_evaluate


def test_build_model_pipelines_contains_required_algorithms() -> None:
    pipelines = build_model_pipelines(random_state=42)
    assert set(pipelines.keys()) == {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
    }


def test_train_and_evaluate_on_fixture(sample_csv_path: Path, tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    result = train_and_evaluate(
        dataset_path=sample_csv_path,
        models_dir=models_dir,
        random_state=42,
        test_size=0.25,
    )

    metadata = result["metadata"]
    eval_data = result["evaluation"]

    assert metadata["selected_model"] in {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
    }
    assert (models_dir / "model_metadata.json").exists()
    assert (models_dir / "evaluation_results.json").exists()

    for model_name, metrics in eval_data["test_results"].items():
        for metric_key in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
            assert 0.0 <= metrics[metric_key] <= 1.0, f"{model_name} {metric_key} out of range"
        cm = metrics["confusion_matrix"]
        assert cm["tp"] + cm["fp"] + cm["fn"] + cm["tn"] == metadata["dataset"]["num_test_rows"]
