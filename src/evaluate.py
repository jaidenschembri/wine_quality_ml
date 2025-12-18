"""EDA plotting utilities and regression/classification evaluation helpers."""

from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

import config

sns.set_theme(style="whitegrid")


def _ensure_figures_dir():
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return config.FIGURES_DIR


def plot_quality_distribution(df: pd.DataFrame) -> Path:
    """Save histogram of quality scores."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(x="quality", data=df, ax=ax, palette="Blues_d")
    ax.set_title("Distribution of Wine Quality Scores")
    ax.set_xlabel("Quality Score")
    ax.set_ylabel("Count")

    output_path = _ensure_figures_dir() / "quality_distribution.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and R² for regression predictions."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)
    return {"mae": mae, "rmse": rmse, "r2": r2}


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _model_slug(model_name):
    return model_name.lower().replace(" ", "_")


def plot_pred_vs_actual(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str
) -> Path:
    """Save predicted vs actual scatter plot."""

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.6, edgecolor="none")
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    ax.plot([min_val, max_val], [min_val, max_val], color="red", linestyle="--")
    ax.set_xlabel("Actual Quality")
    ax.set_ylabel("Predicted Quality")
    ax.set_title(f"Predicted vs Actual — {model_name}")

    output_path = _ensure_figures_dir() / f"pred_vs_actual_{_model_slug(model_name)}.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_residuals_vs_pred(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str
) -> Path:
    """Save residuals vs predicted scatter plot."""

    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_pred, residuals, alpha=0.6, edgecolor="none")
    ax.axhline(0, color="red", linestyle="--")
    ax.set_xlabel("Predicted Quality")
    ax.set_ylabel("Residual (Actual - Predicted)")
    ax.set_title(f"Residuals vs Predicted — {model_name}")

    output_path = _ensure_figures_dir() / f"residuals_vs_pred_{_model_slug(model_name)}.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_residual_distribution(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str
) -> Path:
    """Save histogram of residuals."""

    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.histplot(residuals, bins=30, kde=False, ax=ax)
    ax.axvline(0, color="red", linestyle="--")
    ax.set_xlabel("Residual (Actual - Predicted)")
    ax.set_ylabel("Count")
    ax.set_title(f"Residual Distribution — {model_name}")

    output_path = _ensure_figures_dir() / f"residual_distribution_{_model_slug(model_name)}.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str, class_labels: List[str]
) -> Path:
    """Save confusion matrix heatmap with consistent class ordering."""

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=class_labels,
        yticklabels=class_labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")

    output_path = _ensure_figures_dir() / f"confusion_matrix_{_model_slug(model_name)}.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_logistic_coefficients(
    coef_df: pd.DataFrame, model_name: str, top_n: int = 10
) -> Path:
    """Save horizontal bar plot of top absolute logistic coefficients."""

    top_df = coef_df.head(top_n)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(
        data=top_df,
        x="coefficient",
        y="feature",
        hue="feature",
        orient="h",
        palette="vlag",
        legend=False,
        ax=ax,
    )
    ax.set_title(f"Top {top_n} Logistic Regression Coefficients")
    ax.set_xlabel("Coefficient (positive → higher high_quality likelihood)")
    ax.set_ylabel("Feature")

    output_path = _ensure_figures_dir() / "logistic_regression_coefficients.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_correlation_heatmap(df: pd.DataFrame) -> Path:
    """Save correlation heatmap for numeric features."""

    numeric_cols: Iterable[str] = df.select_dtypes(include=["number"]).columns
    corr_matrix = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        cmap="RdBu_r",
        center=0,
        annot=False,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap")

    output_path = _ensure_figures_dir() / "correlation_heatmap.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_quality_by_wine_type(df: pd.DataFrame) -> Path:
    """Save boxplot of quality grouped by wine type."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(x="wine_type", y="quality", data=df, ax=ax, palette="Set2")
    ax.set_title("Wine Quality by Type (Red vs White)")
    ax.set_xlabel("Wine Type")
    ax.set_ylabel("Quality Score")

    output_path = _ensure_figures_dir() / "quality_by_wine_type.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_feature_distributions_by_quality(df: pd.DataFrame, features: List[str]) -> Path:
    """Plot distributions of key features across quality scores."""
    # Focus on the most informative features
    key_features = features[:4] if len(features) >= 4 else features

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, feature in enumerate(key_features):
        sns.violinplot(x="quality", y=feature, data=df, ax=axes[idx], hue="quality", palette="muted", legend=False)
        axes[idx].set_title(f"{feature} by Quality Score")
        axes[idx].set_xlabel("Quality Score")
        axes[idx].set_ylabel(feature)

    output_path = _ensure_figures_dir() / "feature_distributions_by_quality.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
