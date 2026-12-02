"""Classification evaluation metrics, ROC data, and threshold analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline


def evaluate_classifier(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Evaluate a fitted classification pipeline on a dataset.

    Positive class is 1 (Churn = Yes).

    Args:
        model: Fitted scikit-learn Pipeline supporting `predict_proba`.
        X_test: Evaluation feature DataFrame.
        y_test: True binary target Series (1 = Yes, 0 = No).
        threshold: Probability threshold for positive classification.

    Returns:
        Dictionary of evaluation metrics, confusion matrix counts, and ROC curve data.
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    fpr, tpr, roc_thresholds = roc_curve(y_test, y_prob)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["Retained (No)", "Churned (Yes)"],
            output_dict=True,
            zero_division=0,
        ),
        "roc_curve": {
            "fpr": [float(x) for x in fpr],
            "tpr": [float(x) for x in tpr],
            "thresholds": [float(x) for x in roc_thresholds],
        },
    }


def compute_threshold_tradeoffs(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Compute precision, recall, F1, and accuracy across probability thresholds.

    Intended for use on training/validation predictions (not test-set tuning).
    """
    grid = thresholds or [round(t, 2) for t in np.arange(0.20, 0.81, 0.05)]
    rows: list[dict[str, float]] = []
    for t in grid:
        y_pred = (y_prob >= t).astype(int)
        rows.append(
            {
                "threshold": float(t),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def build_comparison_table(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Create a clean DataFrame comparing models across test-set metrics."""
    rows = []
    for model_name, metrics in results.items():
        cm = metrics["confusion_matrix"]
        rows.append(
            {
                "Model": model_name,
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1-Score": metrics["f1_score"],
                "ROC-AUC": metrics["roc_auc"],
                "TP": cm["tp"],
                "FP": cm["fp"],
                "FN": cm["fn"],
                "TN": cm["tn"],
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values(by=["F1-Score", "Recall", "ROC-AUC"], ascending=False).reset_index(drop=True)
