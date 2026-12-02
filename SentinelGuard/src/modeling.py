"""Model training, evaluation, comparison, selection, and persistence utilities."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    EVALUATION_RESULTS_PATH,
    FEATURE_NAMES,
    FINAL_MODEL_PATH,
    HIGH_RISK_THRESHOLD,
    LOGISTIC_MODEL_PATH,
    LOW_RISK_THRESHOLD,
    MODEL_COMPARISON_CSV_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    RF_MODEL_PATH,
)


def build_logistic_regression_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """Create a leakage-free pipeline with median imputation, scaling, and Logistic Regression."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_random_forest_pipeline(
    random_state: int = RANDOM_STATE,
    n_estimators: int = 100,
    max_depth: int | None = 16,
) -> Pipeline:
    """Create a leakage-free pipeline with median imputation and Random Forest."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def evaluate_model(
    model_name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate a fitted pipeline on untouched test data and return real metrics."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    fpr, tpr, _ = roc_curve(y_test, y_prob)

    metrics = {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 6),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 6),
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }

    curve_data = {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "roc_auc": metrics["roc_auc"],
    }
    return metrics, curve_data


def plot_confusion_matrices(
    eval_results: list[dict[str, Any]],
    outputs_dir: Path = OUTPUTS_DIR,
) -> Path:
    """Save side-by-side confusion matrix heatmaps for all evaluated models."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(eval_results), figsize=(6 * len(eval_results), 5))
    if len(eval_results) == 1:
        axes = [axes]

    labels = ["Legitimate (0)", "Fraudulent (1)"]
    for ax, res in zip(axes, eval_results):
        cm_array = np.array(res["confusion_matrix"]["matrix"])
        sns.heatmap(
            cm_array,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            annot_kws={"size": 11, "weight": "bold"},
        )
        ax.set_title(f"{res['model_name']}\nConfusion Matrix", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

    fig.tight_layout()
    out_path = outputs_dir / "confusion_matrices.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_roc_curves(
    curve_data: dict[str, dict[str, Any]],
    outputs_dir: Path = OUTPUTS_DIR,
) -> Path:
    """Save combined ROC curve plot comparing evaluated models."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))

    palette = ["#2E86AB", "#D9534F", "#3B7A57"]
    for idx, (model_name, data) in enumerate(curve_data.items()):
        color = palette[idx % len(palette)]
        ax.plot(
            data["fpr"],
            data["tpr"],
            color=color,
            linewidth=2.2,
            label=f"{model_name} (ROC-AUC = {data['roc_auc']:.4f})",
        )

    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.2, label="Random Baseline (AUC = 0.5000)")
    ax.set_title("ROC Curve Comparison on Untouched Test Set", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Fraud Recall)")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()

    out_path = outputs_dir / "roc_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_feature_importances(
    lr_pipeline: Pipeline,
    rf_pipeline: Pipeline,
    feature_names: list[str] = FEATURE_NAMES,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, list[dict[str, float]]]:
    """Plot and return top global feature importances from both models."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    lr_clf = lr_pipeline.named_steps["classifier"]
    rf_clf = rf_pipeline.named_steps["classifier"]

    lr_coefs = np.abs(lr_clf.coef_[0])
    rf_imps = rf_clf.feature_importances_

    lr_df = (
        pd.DataFrame({"feature": feature_names, "importance": lr_coefs})
        .sort_values("importance", ascending=False)
        .head(12)
        .sort_values("importance", ascending=True)
    )
    rf_df = (
        pd.DataFrame({"feature": feature_names, "importance": rf_imps})
        .sort_values("importance", ascending=False)
        .head(12)
        .sort_values("importance", ascending=True)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    axes[0].barh(lr_df["feature"], lr_df["importance"], color="#2E86AB", edgecolor="black", alpha=0.88)
    axes[0].set_title("Logistic Regression: Top |Standardized Coefficients|", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Absolute Coefficient Magnitude")

    axes[1].barh(rf_df["feature"], rf_df["importance"], color="#3B7A57", edgecolor="black", alpha=0.88)
    axes[1].set_title("Random Forest: Top Gini Feature Importances", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Mean Decrease in Impurity")

    fig.suptitle("Global Feature Importance Comparison", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    out_path = outputs_dir / "feature_importance.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "logistic_regression_top": [
            {"feature": row["feature"], "importance": round(float(row["importance"]), 6)}
            for _, row in lr_df.sort_values("importance", ascending=False).iterrows()
        ],
        "random_forest_top": [
            {"feature": row["feature"], "importance": round(float(row["importance"]), 6)}
            for _, row in rf_df.sort_values("importance", ascending=False).iterrows()
        ],
    }


def select_best_model(eval_results: list[dict[str, Any]]) -> tuple[str, str]:
    """Select the final model using F1-score, ROC-AUC, and Recall from real results."""
    ranked = sorted(
        eval_results,
        key=lambda m: (m["f1_score"], m["roc_auc"], m["recall"]),
        reverse=True,
    )
    best = ranked[0]
    if len(ranked) > 1:
        runner_up = ranked[1]
        rationale = (
            f"{best['model_name']} was selected as the final model based on untouched test-set performance: "
            f"it achieved an F1-score of {best['f1_score']:.4f} (vs {runner_up['f1_score']:.4f} for {runner_up['model_name']}), "
            f"Precision of {best['precision']:.4f} (vs {runner_up['precision']:.4f}), "
            f"Recall of {best['recall']:.4f} (vs {runner_up['recall']:.4f}), "
            f"and ROC-AUC of {best['roc_auc']:.4f} (vs {runner_up['roc_auc']:.4f}). "
            f"In fraud detection, F1-score and ROC-AUC balance catching actual fraudulent transactions (Recall) "
            f"against minimizing false alarms on legitimate customers (Precision)."
        )
    else:
        rationale = (
            f"{best['model_name']} was selected with F1-score {best['f1_score']:.4f}, "
            f"Recall {best['recall']:.4f}, Precision {best['precision']:.4f}, and ROC-AUC {best['roc_auc']:.4f}."
        )
    return best["model_name"], rationale


def save_training_outputs(
    pipelines: dict[str, Pipeline],
    eval_results: list[dict[str, Any]],
    curve_data: dict[str, dict[str, Any]],
    feature_importances: dict[str, list[dict[str, float]]],
    training_stats: dict[str, Any],
    best_model_name: str,
    selection_reason: str,
    models_dir: Path = MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, Path]:
    """Save trained pipelines with Joblib and evaluation summaries to outputs/."""
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    lr_path = models_dir / LOGISTIC_MODEL_PATH.name
    rf_path = models_dir / RF_MODEL_PATH.name
    final_path = models_dir / FINAL_MODEL_PATH.name

    joblib.dump(pipelines["Logistic Regression"], lr_path)
    joblib.dump(pipelines["Random Forest"], rf_path)

    best_metrics = next(m for m in eval_results if m["model_name"] == best_model_name)
    final_bundle = {
        "pipeline": pipelines[best_model_name],
        "model_name": best_model_name,
        "feature_names": FEATURE_NAMES,
        "training_stats": training_stats,
        "metrics": best_metrics,
        "selection_reason": selection_reason,
        "threshold": HIGH_RISK_THRESHOLD,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(final_bundle, final_path)

    # Save tabular comparison CSV
    comparison_rows = [
        {
            "Model": m["model_name"],
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1-Score": m["f1_score"],
            "ROC-AUC": m["roc_auc"],
            "True Positives (Fraud Caught)": m["confusion_matrix"]["tp"],
            "False Negatives (Fraud Missed)": m["confusion_matrix"]["fn"],
            "False Positives (False Alarms)": m["confusion_matrix"]["fp"],
            "True Negatives": m["confusion_matrix"]["tn"],
        }
        for m in eval_results
    ]
    comparison_csv_path = outputs_dir / MODEL_COMPARISON_CSV_PATH.name
    pd.DataFrame(comparison_rows).to_csv(comparison_csv_path, index=False)

    # Save full evaluation JSON
    evaluation_payload = {
        "selected_model": best_model_name,
        "selection_reason": selection_reason,
        "why_accuracy_is_not_enough": (
            "Credit card fraud is extremely rare (under 0.2% of transactions in this dataset). "
            "A naive classifier that predicts every transaction as legitimate (Class 0) would achieve "
            "over 99.8% accuracy while missing 100% of actual fraud. Therefore, fraud detection relies "
            "on Recall (how many real frauds are caught), Precision (how reliable fraud alerts are), "
            "F1-score (harmonic balance of Precision and Recall), and ROC-AUC (ranking quality across thresholds)."
        ),
        "models": eval_results,
        "feature_importances": feature_importances,
        "trained_at_utc": final_bundle["trained_at_utc"],
    }
    eval_json_path = outputs_dir / EVALUATION_RESULTS_PATH.name
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2)

    return {
        "logistic_model": lr_path,
        "random_forest_model": rf_path,
        "final_model": final_path,
        "comparison_csv": comparison_csv_path,
        "evaluation_json": eval_json_path,
    }


def load_final_model_bundle(model_path: Path = FINAL_MODEL_PATH) -> dict[str, Any]:
    """Load the saved final model bundle from disk without retraining."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found at '{path}'. Run 'python train_model.py' first."
        )
    bundle = joblib.load(path)
    required_keys = {"pipeline", "model_name", "feature_names"}
    missing = required_keys - set(bundle.keys())
    if missing:
        raise ValueError(f"Saved model bundle is missing required keys: {sorted(missing)}")
    return bundle


def classify_risk_tier(fraud_probability: float) -> str:
    """Map fraud probability to a human-readable risk tier."""
    if fraud_probability >= HIGH_RISK_THRESHOLD:
        return "High Risk"
    if fraud_probability >= LOW_RISK_THRESHOLD:
        return "Moderate Risk"
    return "Low Risk"


def predict_transaction(
    bundle: dict[str, Any],
    ordered_features_df: pd.DataFrame,
) -> dict[str, Any]:
    """Predict transaction class and fraud probability using the saved pipeline."""
    expected_features = list(bundle["feature_names"])
    if list(ordered_features_df.columns) != expected_features:
        ordered_features_df = ordered_features_df[expected_features]

    pipeline: Pipeline = bundle["pipeline"]
    fraud_probability = float(pipeline.predict_proba(ordered_features_df)[0, 1])
    threshold = float(bundle.get("threshold", HIGH_RISK_THRESHOLD))
    predicted_class = int(fraud_probability >= threshold)
    status = "Potentially Fraudulent" if predicted_class == 1 else "Likely Legitimate"

    return {
        "predicted_class": predicted_class,
        "status": status,
        "fraud_probability": fraud_probability,
        "risk_score_percent": round(fraud_probability * 100.0, 2),
        "risk_tier": classify_risk_tier(fraud_probability),
        "model_name": bundle["model_name"],
        "threshold": threshold,
    }
