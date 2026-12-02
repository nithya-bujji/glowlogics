"""Explainable risk scoring helpers for individual transaction predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _extract_feature_importances(bundle: dict[str, Any]) -> np.ndarray:
    """Extract normalized global feature importance weights from the saved pipeline."""
    pipeline = bundle["pipeline"]
    feature_names = bundle["feature_names"]
    classifier = pipeline.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):
        raw_weights = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        raw_weights = np.abs(np.asarray(classifier.coef_[0], dtype=float))
    else:
        raw_weights = np.ones(len(feature_names), dtype=float)

    total = float(raw_weights.sum())
    if total > 0:
        return raw_weights / total
    return np.full(len(feature_names), 1.0 / len(feature_names), dtype=float)


def explain_transaction_risk(
    bundle: dict[str, Any],
    ordered_features_df: pd.DataFrame,
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Generate human-readable feature-level risk explanations for a transaction."""
    feature_names = list(bundle["feature_names"])
    row = ordered_features_df[feature_names].iloc[0]

    training_stats = bundle.get("training_stats", {})
    legit_baseline = training_stats.get("legitimate_baseline", {})
    overall_stats = training_stats.get("overall", {})

    importances = _extract_feature_importances(bundle)
    pipeline = bundle["pipeline"]
    classifier = pipeline.named_steps["classifier"]

    # Exact linear log-odds contributions when the selected model is Logistic Regression
    lr_contributions: np.ndarray | None = None
    if hasattr(classifier, "coef_") and "scaler" in pipeline.named_steps:
        imputed = pipeline.named_steps["imputer"].transform(ordered_features_df[feature_names])
        scaled = pipeline.named_steps["scaler"].transform(imputed)
        lr_contributions = scaled[0] * classifier.coef_[0]

    explanations: list[dict[str, Any]] = []
    for idx, feat in enumerate(feature_names):
        val = float(row[feat])
        baseline = legit_baseline.get(feat) or overall_stats.get(feat) or {}
        ref_mean = float(baseline.get("mean", 0.0))
        ref_std = float(baseline.get("std", 1.0))
        if ref_std <= 1e-9:
            ref_std = 1.0

        z_score = (val - ref_mean) / ref_std
        importance = float(importances[idx])

        if lr_contributions is not None:
            contribution = float(lr_contributions[idx])
            impact_score = abs(contribution)
            direction = "increases fraud risk" if contribution > 0 else "supports legitimate behavior"
        else:
            contribution = None
            impact_score = importance * min(abs(z_score), 10.0)
            direction = (
                "unusually high vs legitimate baseline"
                if z_score > 1.5
                else "unusually low vs legitimate baseline"
                if z_score < -1.5
                else "within typical legitimate range"
            )

        if abs(z_score) >= 2.0:
            deviation_text = f"{abs(z_score):.1f} std {'above' if z_score > 0 else 'below'} legitimate average"
        elif abs(z_score) >= 0.75:
            deviation_text = f"{abs(z_score):.1f} std {'above' if z_score > 0 else 'below'} legitimate average"
        else:
            deviation_text = "close to typical legitimate average"

        explanations.append(
            {
                "feature": feat,
                "value": round(val, 4),
                "legit_mean": round(ref_mean, 4),
                "z_score": round(z_score, 2),
                "model_importance_pct": round(importance * 100.0, 2),
                "impact_score": round(impact_score, 4),
                "linear_contribution": round(contribution, 4) if contribution is not None else None,
                "summary": f"{feat} = {val:.3f} ({deviation_text}; {direction}).",
            }
        )

    explanations.sort(key=lambda item: item["impact_score"], reverse=True)
    return explanations[:top_n]
