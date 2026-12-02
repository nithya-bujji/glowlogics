"""Streamlit web dashboard for SentinelGuard fraud detection and explainable risk scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import (
    DATASET_PATH,
    EDA_SUMMARY_PATH,
    EVALUATION_RESULTS_PATH,
    FEATURE_NAMES,
    FINAL_MODEL_PATH,
    INSPECTION_REPORT_PATH,
    KAGGLE_DATASET_URL,
    MODEL_COMPARISON_CSV_PATH,
    OUTPUTS_DIR,
    PCA_FEATURES,
)
from src.data_preprocessing import validate_transaction_input
from src.explainability import explain_transaction_risk
from src.modeling import load_final_model_bundle, predict_transaction

st.set_page_config(
    page_title="SentinelGuard — Fraud Detection & Risk Scoring",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def get_saved_model_bundle() -> dict[str, Any] | None:
    """Load the saved model pipeline once per server session (never retrain on startup)."""
    if not FINAL_MODEL_PATH.exists():
        return None
    return load_final_model_bundle(FINAL_MODEL_PATH)


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    """Safely load a JSON artifact if it exists on disk."""
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_missing_artifacts_notice() -> None:
    """Show clear instructions when models/outputs have not been generated yet."""
    st.warning(
        "Trained model and evaluation outputs were not found yet. "
        "SentinelGuard never fabricates metrics or retrains automatically on dashboard startup."
    )
    st.markdown(
        f"""
### How to Train the Models First

1. **Download the dataset** from Kaggle: [Credit Card Fraud Detection]({KAGGLE_DATASET_URL})
2. **Place `creditcard.csv`** inside the project `data/` folder:
   `{DATASET_PATH}`
3. **Run the training script** in your terminal:
   ```bash
   python train_model.py
   ```
4. **Refresh this dashboard** after training completes.
"""
    )


def render_home_page(
    model_bundle: dict[str, Any] | None,
    inspection_data: dict[str, Any] | None,
) -> None:
    """Render the Home Dashboard page."""
    st.title("SentinelGuard — Banking Fraud Detection & Explainable Risk Scoring System")
    st.caption(
        "Prototype Machine Learning application for analyzing banking transactions, "
        "estimating fraud probability, and explaining key risk factors."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        dataset_ready = DATASET_PATH.exists()
        st.metric("Dataset Status", "Available" if dataset_ready else "Missing")
    with col2:
        st.metric(
            "Model Status",
            f"Loaded ({model_bundle['model_name']})" if model_bundle else "Not Trained Yet",
        )
    with col3:
        if inspection_data:
            rows = inspection_data["cleaning"]["final_rows"]
            st.metric("Cleaned Transactions", f"{rows:,}")
        else:
            st.metric("Required Features", "30 (Time, V1-V28, Amount)")

    st.markdown("---")

    left_col, right_col = st.columns([1.3, 1.0])

    with left_col:
        st.subheader("Project Overview & Purpose")
        st.markdown(
            """
**SentinelGuard** analyzes numerical credit card transaction features (`Time`, `V1`–`V28`, and `Amount`)
to estimate whether a transaction is **Likely Legitimate (Class 0)** or **Potentially Fraudulent (Class 1)**.

Beyond a binary prediction, the system produces:
- A **Fraud Risk Probability (0%–100%)** and **Risk Tier** (`Low`, `Moderate`, or `High`).
- **Explainable Risk Factors** highlighting which transaction features contributed most to the score.

> **Important Prototype Notice:** SentinelGuard is an educational and analytical prototype built for fraud
> risk analysis. It does **not** connect to real banking networks, guarantee fraud detection, or block payments.
"""
        )

    with right_col:
        st.subheader("Machine Learning Workflow")
        st.markdown(
            """
1. **Load & Inspect Data:** Verify schema, check missing values, and inspect severe class imbalance.
2. **Clean & Split Safely:** Remove exact duplicates and apply a **stratified 80/20 split** before any scaling.
3. **Train Balanced Models:** Train **Logistic Regression** (with `StandardScaler`) and **Random Forest** using balanced class weights on training data only.
4. **Evaluate Honestly:** Compare Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrices, and ROC Curves on untouched test data.
5. **Save & Explain:** Persist the selected pipeline with Joblib and load it here for instant, explainable risk scoring.
"""
        )

    if model_bundle is None:
        st.markdown("---")
        render_missing_artifacts_notice()


def render_eda_page(
    inspection_data: dict[str, Any] | None,
    eda_summary: dict[str, Any] | None,
) -> None:
    """Render the Exploratory Data Analysis page."""
    st.title("Exploratory Data Analysis (EDA)")
    st.markdown(
        "Visualizations and summary statistics generated from the actual dataset during training."
    )

    if inspection_data is None or eda_summary is None:
        render_missing_artifacts_notice()
        return

    raw = inspection_data["raw_dataset"]
    cleaning = inspection_data["cleaning"]
    split = inspection_data["split"]
    cls = raw["class_distribution"]

    st.subheader("Dataset Inspection & Splitting Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Raw Rows", f"{raw['rows']:,}")
    m2.metric("Missing Values", f"{raw['total_missing_values']:,}")
    m3.metric("Duplicates Removed", f"{cleaning['duplicates_removed']:,}")
    m4.metric("Fraud Rate (Raw)", f"{cls['fraudulent_percentage']:.3f}%")

    st.info(
        f"After cleaning, **{cleaning['final_rows']:,}** unique transactions were split using "
        f"a reproducible stratified split (random seed `{split['random_state']}`): "
        f"**{split['train_rows']:,}** training rows ({split['train_fraud_count']:,} fraud) and "
        f"**{split['test_rows']:,}** untouched test rows ({split['test_fraud_count']:,} fraud)."
    )

    st.markdown("---")
    st.subheader("Visualizations")

    visualizations = eda_summary.get("visualizations", [])
    for viz in visualizations:
        img_path = OUTPUTS_DIR / viz["filename"]
        st.markdown(f"#### {viz['title']}")
        if img_path.exists():
            st.image(str(img_path), use_container_width=True)
        else:
            st.warning(f"Image file not found: `{img_path}`")
        st.write(viz.get("explanation", ""))
        st.markdown("---")


def render_model_performance_page(eval_data: dict[str, Any] | None) -> None:
    """Render the Model Performance & Comparison page."""
    st.title("Model Performance & Evaluation")
    st.markdown(
        "Actual metrics computed on the untouched stratified test set (never fabricated or hardcoded)."
    )

    if eval_data is None:
        render_missing_artifacts_notice()
        return

    st.success(f"**Selected Final Model:** {eval_data['selected_model']}")
    st.write(eval_data["selection_reason"])

    st.info(f"**Why Accuracy Alone Is Misleading:** {eval_data['why_accuracy_is_not_enough']}")

    st.subheader("Model Comparison Table")
    if MODEL_COMPARISON_CSV_PATH.exists():
        comparison_df = pd.read_csv(MODEL_COMPARISON_CSV_PATH)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    else:
        st.dataframe(pd.DataFrame(eval_data["models"]), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Detailed Metrics by Model")
    model_cols = st.columns(len(eval_data["models"]))
    for col, model_res in zip(model_cols, eval_data["models"]):
        with col:
            st.markdown(f"#### {model_res['model_name']}")
            st.metric("Accuracy", f"{model_res['accuracy']:.4f}")
            st.metric("Precision (Fraud)", f"{model_res['precision']:.4f}")
            st.metric("Recall (Fraud)", f"{model_res['recall']:.4f}")
            st.metric("F1-Score", f"{model_res['f1_score']:.4f}")
            st.metric("ROC-AUC", f"{model_res['roc_auc']:.4f}")

    st.markdown("---")
    chart_col1, chart_col2 = st.columns(2)

    cm_path = OUTPUTS_DIR / "confusion_matrices.png"
    roc_path = OUTPUTS_DIR / "roc_curves.png"
    fi_path = OUTPUTS_DIR / "feature_importance.png"

    with chart_col1:
        st.subheader("Confusion Matrices")
        if cm_path.exists():
            st.image(str(cm_path), use_container_width=True)
            st.caption(
                "Shows True Negatives, False Positives (false alarms), "
                "False Negatives (missed fraud), and True Positives (caught fraud)."
            )

    with chart_col2:
        st.subheader("ROC Curves")
        if roc_path.exists():
            st.image(str(roc_path), use_container_width=True)
            st.caption(
                "Plots True Positive Rate (Recall) against False Positive Rate across all thresholds. "
                "Higher AUC indicates stronger separation between legitimate and fraudulent transactions."
            )

    if fi_path.exists():
        st.markdown("---")
        st.subheader("Global Feature Importance")
        st.image(str(fi_path), use_container_width=True)
        st.caption(
            "Displays which features contributed most strongly to each trained model globally."
        )


def _get_default_feature_values(model_bundle: dict[str, Any]) -> dict[str, float]:
    """Return median feature values from training data as safe form defaults."""
    overall_stats = model_bundle.get("training_stats", {}).get("overall", {})
    defaults: dict[str, float] = {}
    for feat in FEATURE_NAMES:
        if feat in overall_stats:
            defaults[feat] = round(float(overall_stats[feat]["median"]), 4)
        else:
            defaults[feat] = 0.0
    return defaults


def render_prediction_page(model_bundle: dict[str, Any] | None) -> None:
    """Render the Transaction Prediction & Explainable Risk Scoring page."""
    st.title("Transaction Prediction & Explainable Risk Scoring")
    st.markdown(
        "Enter transaction features (`Time`, `Amount`, and PCA components `V1`–`V28`) "
        "to compute a fraud risk probability using the saved model pipeline."
    )

    if model_bundle is None:
        render_missing_artifacts_notice()
        return

    defaults = _get_default_feature_values(model_bundle)

    # Initialize session state for inputs so defaults can be reset cleanly
    for feat, default_val in defaults.items():
        state_key = f"input_{feat}"
        if state_key not in st.session_state:
            st.session_state[state_key] = default_val

    if st.button("Reset Inputs to Typical Training Medians"):
        for feat, default_val in defaults.items():
            st.session_state[f"input_{feat}"] = default_val
        st.rerun()

    with st.form("transaction_prediction_form"):
        st.subheader("Core Transaction Details")
        top_c1, top_c2 = st.columns(2)
        with top_c1:
            st.number_input(
                "Time (seconds elapsed since first transaction)",
                min_value=0.0,
                step=100.0,
                format="%.2f",
                key="input_Time",
            )
        with top_c2:
            st.number_input(
                "Amount (transaction value)",
                min_value=0.0,
                step=5.0,
                format="%.2f",
                key="input_Amount",
            )

        with st.expander("PCA Transformed Features (V1 to V28)", expanded=True):
            st.caption(
                "V1–V28 are anonymized numerical Principal Component features from the dataset. "
                "Default values represent training-set medians."
            )
            cols_per_row = 4
            for i in range(0, len(PCA_FEATURES), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for col_widget, feat in zip(row_cols, PCA_FEATURES[i : i + cols_per_row]):
                    with col_widget:
                        st.number_input(
                            feat,
                            step=0.1,
                            format="%.4f",
                            key=f"input_{feat}",
                        )

        submitted = st.form_submit_button("Analyze Transaction Risk", type="primary")

    if submitted:
        raw_inputs = {feat: st.session_state[f"input_{feat}"] for feat in FEATURE_NAMES}
        is_valid, errors, ordered_df = validate_transaction_input(raw_inputs)

        if not is_valid or ordered_df is None:
            for err in errors:
                st.error(err)
            return

        result = predict_transaction(model_bundle, ordered_df)
        explanations = explain_transaction_risk(model_bundle, ordered_df, top_n=8)

        st.markdown("---")
        st.subheader("Risk Assessment Result")

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Prediction Status", result["status"])
        r2.metric("Predicted Class", str(result["predicted_class"]))
        r3.metric("Fraud Risk Probability", f"{result['risk_score_percent']:.2f}%")
        r4.metric("Risk Tier", result["risk_tier"])

        st.progress(min(max(result["fraud_probability"], 0.0), 1.0))

        if result["predicted_class"] == 1:
            st.error(
                f"**Potentially Fraudulent** — Model `{result['model_name']}` estimated a "
                f"**{result['risk_score_percent']:.2f}%** fraud risk probability "
                f"(classification threshold: {result['threshold']:.2f})."
            )
        else:
            st.success(
                f"**Likely Legitimate** — Model `{result['model_name']}` estimated a "
                f"**{result['risk_score_percent']:.2f}%** fraud risk probability "
                f"(classification threshold: {result['threshold']:.2f})."
            )

        st.subheader("Explainable Risk Factors (Top Feature Contributions)")
        st.caption(
            "Shows which features had the largest impact or deviated most strongly from "
            "typical legitimate transactions in the training set."
        )
        for item in explanations[:5]:
            st.markdown(f"- {item['summary']}")

        exp_df = pd.DataFrame(explanations)[
            ["feature", "value", "legit_mean", "z_score", "model_importance_pct", "impact_score"]
        ].rename(
            columns={
                "feature": "Feature",
                "value": "Input Value",
                "legit_mean": "Legitimate Avg (Train)",
                "z_score": "Std Deviations (Z-Score)",
                "model_importance_pct": "Model Importance (%)",
                "impact_score": "Risk Impact Score",
            }
        )
        st.dataframe(exp_df, use_container_width=True, hide_index=True)

        st.warning(
            "**Disclaimer:** The fraud risk probability is a statistical estimate generated by a "
            "Machine Learning model trained on historical data. It is **not a guarantee** of fraud or "
            "legitimacy, and this prototype system does **not** prevent or block banking transactions."
        )


def main() -> None:
    """Main Streamlit application entry point."""
    model_bundle = get_saved_model_bundle()
    inspection_data = load_json_if_exists(INSPECTION_REPORT_PATH)
    eda_summary = load_json_if_exists(EDA_SUMMARY_PATH)
    eval_data = load_json_if_exists(EVALUATION_RESULTS_PATH)

    st.sidebar.title("SentinelGuard")
    st.sidebar.caption("Explainable Fraud Risk Scoring")

    if model_bundle:
        st.sidebar.success(f"Model Ready: {model_bundle['model_name']}")
    else:
        st.sidebar.warning("Model Not Trained Yet")

    page = st.sidebar.radio(
        "Navigation",
        options=[
            "Home Dashboard",
            "Exploratory Data Analysis",
            "Model Performance",
            "Transaction Prediction",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Prototype for educational fraud analysis only. Does not block live payments."
    )

    if page == "Home Dashboard":
        render_home_page(model_bundle, inspection_data)
    elif page == "Exploratory Data Analysis":
        render_eda_page(inspection_data, eda_summary)
    elif page == "Model Performance":
        render_model_performance_page(eval_data)
    elif page == "Transaction Prediction":
        render_prediction_page(model_bundle)


if __name__ == "__main__":
    main()
