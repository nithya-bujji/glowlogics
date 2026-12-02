"""Model training, evaluation, comparison, plotting, and Joblib persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from src.config import (
    EVALUATION_RESULTS_PATH,
    EVAL_PLOTS,
    FINAL_MODEL_PATH,
    MODEL_ARTIFACTS,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
)
from src.data_preprocessing import build_preprocessor


def build_model_pipelines() -> dict[str, Pipeline]:
    """Create the three scikit-learn regression pipelines with leakage-free preprocessing."""
    regressors = {
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=120,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.08,
            random_state=RANDOM_STATE,
        ),
    }

    pipelines: dict[str, Pipeline] = {}
    for name, regressor in regressors.items():
        pipelines[name] = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", regressor),
            ]
        )
    return pipelines


def compute_regression_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute R2, RMSE, and MAE from actual model predictions."""
    return {
        "r2_score": round(float(r2_score(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
    }


def _clean_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer feature names into clean readable labels."""
    if raw_name.startswith("num__"):
        return raw_name[5:]
    if raw_name.startswith("cat__"):
        return raw_name[5:]
    return raw_name


def extract_feature_importances(pipeline: Pipeline, top_n: int = 12) -> list[dict[str, float | str]]:
    """Extract normalized feature importances from a fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    feature_names = [_clean_feature_name(name) for name in preprocessor.get_feature_names_out()]

    if hasattr(regressor, "feature_importances_"):
        raw_scores = np.asarray(regressor.feature_importances_, dtype=float)
    elif hasattr(regressor, "coef_"):
        raw_scores = np.abs(np.asarray(regressor.coef_, dtype=float).ravel())
    else:
        return []

    total = float(raw_scores.sum())
    normalized = raw_scores / total if total > 0 else raw_scores

    ranked = sorted(
        zip(feature_names, normalized),
        key=lambda pair: pair[1],
        reverse=True,
    )[:top_n]

    return [
        {"feature": name, "importance": round(float(score), 4)}
        for name, score in ranked
    ]


def _plot_actual_vs_predicted(
    y_test: pd.Series,
    predictions_by_model: dict[str, np.ndarray],
    metrics_by_model: dict[str, dict[str, float]],
    output_path: Path,
) -> None:
    """Generate side-by-side Actual vs. Predicted scatter plots for all models."""
    model_names = list(predictions_by_model.keys())
    fig, axes = plt.subplots(1, len(model_names), figsize=(15, 4.8), sharex=True, sharey=True)
    if len(model_names) == 1:
        axes = [axes]

    y_vals = np.asarray(y_test, dtype=float)
    min_val = float(y_vals.min())
    max_val = float(y_vals.max())

    colors = ["#6366F1", "#10B981", "#F59E0B"]
    for ax, name, color in zip(axes, model_names, colors):
        preds = predictions_by_model[name]
        m = metrics_by_model[name]
        ax.scatter(y_vals, preds, alpha=0.35, s=16, color=color, edgecolors="none")
        ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.6, label="Ideal (y = x)")
        ax.set_title(f"{name}\nR² = {m['r2_score']:.4f} | RMSE = {m['rmse']:.2f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Actual Adjusted Ride Cost")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)

    axes[0].set_ylabel("Predicted Adjusted Ride Cost")
    fig.suptitle("Actual vs. Predicted Dynamic Ride Prices (Untouched Test Set)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_feature_importance(
    importances: list[dict[str, float | str]],
    model_name: str,
    output_path: Path,
) -> None:
    """Plot horizontal bar chart of top feature importances for the best model."""
    if not importances:
        return

    ordered = list(reversed(importances))
    features = [str(item["feature"]) for item in ordered]
    scores = [float(item["importance"]) * 100.0 for item in ordered]

    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars = ax.barh(features, scores, color="#2563EB", alpha=0.88)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5)
    ax.set_xlim(0, max(scores) * 1.15 if scores else 1.0)
    ax.set_title(f"Top Feature Importances — {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Relative Importance (%)")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    models_dir: Path = MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, Any]:
    """Train all three regression pipelines, evaluate on test data, save models & reports."""
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    pipelines = build_model_pipelines()
    predictions_by_model: dict[str, np.ndarray] = {}
    metrics_by_model: dict[str, dict[str, float]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, pipeline in pipelines.items():
        # Fit strictly on training data so scalers and encoders never see test data
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        fitted_pipelines[name] = pipeline
        predictions_by_model[name] = preds
        metrics_by_model[name] = compute_regression_metrics(y_test, preds)

        artifact_path = models_dir / MODEL_ARTIFACTS[name].name
        joblib.dump(pipeline, artifact_path)

    # Automatically select best model by highest actual test R² score
    best_model_name = max(
        metrics_by_model.keys(),
        key=lambda model_name: metrics_by_model[model_name]["r2_score"],
    )
    best_pipeline = fitted_pipelines[best_model_name]
    best_metrics = metrics_by_model[best_model_name]

    final_model_path = models_dir / FINAL_MODEL_PATH.name
    joblib.dump(best_pipeline, final_model_path)

    feature_importances = extract_feature_importances(best_pipeline, top_n=12)

    actual_vs_pred_path = outputs_dir / EVAL_PLOTS["actual_vs_predicted"].name
    feat_imp_path = outputs_dir / EVAL_PLOTS["feature_importance"].name

    _plot_actual_vs_predicted(y_test, predictions_by_model, metrics_by_model, actual_vs_pred_path)
    _plot_feature_importance(feature_importances, best_model_name, feat_imp_path)

    selection_reason = (
        f"{best_model_name} was automatically selected as the final model because it achieved "
        f"the highest test R² score ({best_metrics['r2_score']:.4f}), along with RMSE of "
        f"{best_metrics['rmse']:.2f} and MAE of {best_metrics['mae']:.2f} on the untouched 20% test set."
    )

    results: dict[str, Any] = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "best_model_name": best_model_name,
        "selection_reason": selection_reason,
        "models": metrics_by_model,
        "feature_importances": feature_importances,
        "metrics_explanation": {
            "r2_score": (
                "R² (Coefficient of Determination) measures what proportion of price variance "
                "the model explains (closer to 1.00 is better)."
            ),
            "rmse": (
                "RMSE (Root Mean Squared Error) measures typical prediction error in currency units "
                "while penalizing large surge-pricing misses more heavily."
            ),
            "mae": (
                "MAE (Mean Absolute Error) shows the average absolute currency error per ride, "
                "which is easy to interpret directly in business terms."
            ),
        },
    }

    eval_json_path = outputs_dir / EVALUATION_RESULTS_PATH.name
    with eval_json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results
