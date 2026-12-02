"""Matplotlib and Seaborn visualization helpers for Customer Churn Prediction."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

# Consistent professional palette
PALETTE_CHURN = {"No": "#2E86AB", "Yes": "#E74C3C"}
PRIMARY_BLUE = "#1F4E79"
ACCENT_CORAL = "#E74C3C"
ACCENT_TEAL = "#2E86AB"
ACCENT_AMBER = "#F39C12"

sns.set_theme(style="whitegrid", context="notebook")


def plot_churn_distribution(df: pd.DataFrame) -> Figure:
    """Plot overall churn count and percentage distribution."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    counts = df["Churn"].value_counts().reindex(["No", "Yes"])
    total = len(df)
    bars = ax.bar(
        ["Retained (No)", "Churned (Yes)"],
        counts.values,
        color=[PALETTE_CHURN["No"], PALETTE_CHURN["Yes"]],
        width=0.55,
    )
    for bar, count in zip(bars, counts.values):
        pct = (count / total) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Overall Customer Churn Distribution", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Customers")
    ax.set_ylim(0, counts.max() * 1.18)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_churn_by_category(
    df: pd.DataFrame,
    column: str,
    title: str | None = None,
    rotate_xticks: int = 0,
) -> Figure:
    """Plot churn rate (%) and customer counts across a categorical feature."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    sns.countplot(
        data=df,
        x=column,
        hue="Churn",
        hue_order=["No", "Yes"],
        palette=PALETTE_CHURN,
        ax=ax,
    )
    ax.set_title(title or f"Churn Distribution by {column}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(column)
    ax.set_ylabel("Customer Count")
    ax.legend(title="Churn", labels=["Retained (No)", "Churned (Yes)"])
    if rotate_xticks:
        ax.tick_params(axis="x", rotation=rotate_xticks)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_churn_rate_by_category(
    df: pd.DataFrame,
    column: str,
    title: str | None = None,
) -> Figure:
    """Plot percentage churn rate per category for direct comparison."""
    rates = (
        df.groupby(column)["Churn"]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .sort_values(ascending=True)
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.barh(rates.index.astype(str), rates.values, color=ACCENT_CORAL, alpha=0.88)
    for bar, val in zip(bars, rates.values):
        ax.text(
            val + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_title(title or f"Churn Rate (%) by {column}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Churn Rate (%)")
    ax.set_xlim(0, max(rates.values.max() * 1.18, 10))
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_numeric_distribution_by_churn(
    df: pd.DataFrame,
    column: str,
    title: str | None = None,
    use_boxplot: bool = False,
) -> Figure:
    """Plot histogram or boxplot of a numerical feature split by Churn."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    if use_boxplot:
        sns.boxplot(
            data=df,
            x="Churn",
            y=column,
            order=["No", "Yes"],
            hue="Churn",
            palette=PALETTE_CHURN,
            legend=False,
            ax=ax,
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Retained (No)", "Churned (Yes)"])
        ax.set_xlabel("Customer Status")
        ax.set_ylabel(column)
    else:
        sns.histplot(
            data=df,
            x=column,
            hue="Churn",
            hue_order=["No", "Yes"],
            palette=PALETTE_CHURN,
            kde=True,
            bins=30,
            alpha=0.5,
            ax=ax,
        )
        ax.set_xlabel(column)
        ax.set_ylabel("Customer Count")
        ax.legend(title="Churn", labels=["Churned (Yes)", "Retained (No)"])

    ax.set_title(title or f"{column} Distribution by Churn", fontsize=13, fontweight="bold", pad=12)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> Figure:
    """Plot correlation heatmap for numerical features and binary churn indicator."""
    corr_df = df[["tenure", "MonthlyCharges", "TotalCharges"]].copy()
    corr_df["Churn_Binary"] = (df["Churn"] == "Yes").astype(int)
    corr_matrix = corr_df.corr()

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Numerical Feature Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(
    cm_dict: dict[str, Any],
    model_name: str,
) -> Figure:
    """Plot a labeled confusion matrix heatmap for a single classifier."""
    matrix = np.array(cm_dict["matrix"])
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Retained (No)", "Churned (Yes)"],
        yticklabels=["Retained (No)", "Churned (Yes)"],
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"{model_name}\nConfusion Matrix", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    fig.tight_layout()
    return fig


def plot_roc_curves(test_results: dict[str, dict[str, Any]]) -> Figure:
    """Plot ROC curves for all evaluated models on the same axes."""
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    colors = [ACCENT_TEAL, ACCENT_AMBER, ACCENT_CORAL, PRIMARY_BLUE]

    for idx, (model_name, metrics) in enumerate(test_results.items()):
        roc = metrics["roc_curve"]
        auc_val = metrics["roc_auc"]
        ax.plot(
            roc["fpr"],
            roc["tpr"],
            label=f"{model_name} (AUC = {auc_val:.4f})",
            linewidth=2.2,
            color=colors[idx % len(colors)],
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="#7F8C8D", linewidth=1.2, label="Random Baseline (AUC = 0.50)")
    ax.set_title("ROC Curves — Test Set Comparison", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right", frameon=True)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_feature_importance(
    importance_df: pd.DataFrame,
    model_name: str,
) -> Figure:
    """Plot horizontal bar chart of top feature importances or coefficients."""
    plot_df = importance_df.sort_values(by="Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    if "Coefficient" in plot_df.columns:
        colors = [
            ACCENT_CORAL if c > 0 else ACCENT_TEAL for c in plot_df["Coefficient"]
        ]
        ax.barh(plot_df["Feature"], plot_df["Coefficient"], color=colors)
        ax.axvline(0, color="#34495E", linewidth=1.0, linestyle="--")
        ax.set_xlabel("Logistic Regression Coefficient (Log-Odds)")
        ax.set_title(
            f"{model_name} — Top Predictive Coefficients\n(Red = Increases Churn Odds, Blue = Supports Retention)",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
    else:
        ax.barh(plot_df["Feature"], plot_df["Importance"], color=PRIMARY_BLUE)
        ax.set_xlabel("Relative Feature Importance (Impurity Reduction)")
        ax.set_title(
            f"{model_name} — Top Predictive Features",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )

    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_threshold_tradeoff(tradeoff_df: pd.DataFrame, model_name: str) -> Figure:
    """Plot precision, recall, and F1-score vs classification threshold."""
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.plot(tradeoff_df["threshold"], tradeoff_df["precision"], marker="o", label="Precision", color=ACCENT_TEAL)
    ax.plot(tradeoff_df["threshold"], tradeoff_df["recall"], marker="s", label="Recall", color=ACCENT_CORAL)
    ax.plot(tradeoff_df["threshold"], tradeoff_df["f1_score"], marker="^", label="F1-Score", color=ACCENT_AMBER)
    ax.axvline(0.50, color="#7F8C8D", linestyle="--", linewidth=1.1, label="Default Threshold (0.50)")
    ax.set_title(
        f"{model_name} — Threshold Trade-off (Training Cross-Validation)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="best", frameon=True)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig
