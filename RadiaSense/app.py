"""Multi-tab Streamlit dashboard for RadiaSense — Explainable Diagnostic Imaging Assistant."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    MODEL_METADATA_PATH,
    MODEL_WEIGHTS_PATH,
    OUTPUTS_DIR,
    RISK_THRESHOLDS,
    SYNTHETIC_DATA_DIR,
)
from src.data_loader import (
    generate_synthetic_scan,
    infer_modality_from_image,
    infer_modality_from_path,
    preprocess_pil_image,
)
from src.gradcam import (
    GradCAM,
    analyze_heatmap_localization,
    create_gradcam_overlay,
    heatmap_to_rgb_image,
)
from src.model import get_device, load_checkpoint
from src.report_generator import CLINICAL_DISCLAIMER, generate_clinical_report

st.set_page_config(
    page_title="RadiaSense — Explainable Diagnostic Imaging Assistant",
    page_icon="🩺",
    layout="wide",
)

EVAL_RESULTS_FILE = OUTPUTS_DIR / "evaluation_results.json"
EDA_SUMMARY_FILE = OUTPUTS_DIR / "eda_summary.json"


@st.cache_resource
def get_loaded_model():
    """Load persisted ResNet weights and metadata once without retraining."""
    device = get_device()
    model, metadata = load_checkpoint(
        weights_path=MODEL_WEIGHTS_FILE_RESOLVED,
        metadata_path=MODEL_METADATA_PATH,
        device=device,
    )
    return model, metadata, device


MODEL_WEIGHTS_FILE_RESOLVED = MODEL_WEIGHTS_PATH


@st.cache_data
def load_json_file(path_str: str) -> dict[str, Any]:
    """Load JSON report from disk."""
    with Path(path_str).open("r", encoding="utf-8") as f:
        return json.load(f)


def check_artifacts_ready() -> bool:
    """Verify trained model weights and evaluation reports exist before rendering."""
    required = [MODEL_WEIGHTS_PATH, EVAL_RESULTS_FILE, EDA_SUMMARY_FILE]
    missing = [p for p in required if not p.exists()]
    if missing:
        st.error(
            "Saved model artifacts or evaluation outputs were not found. "
            "Please run `python train_model.py` inside the `RadiaSense/` directory first."
        )
        st.code("cd RadiaSense\npython train_model.py", language="bash")
        return False
    return True


def _load_sample_case(case_name: str) -> tuple[Image.Image, str]:
    """Load a built-in sample Chest X-Ray or Brain MRI test image."""
    sample_specs = {
        "Chest X-Ray — Normal Sample": ("Chest X-Ray", False, "chest_xray_normal_005.png", 101),
        "Chest X-Ray — Abnormal (Opacity) Sample": ("Chest X-Ray", True, "chest_xray_abnormal_005.png", 102),
        "Brain MRI — Normal Sample": ("Brain MRI", False, "brain_mri_normal_005.png", 103),
        "Brain MRI — Abnormal (Lesion) Sample": ("Brain MRI", True, "brain_mri_abnormal_005.png", 104),
    }
    modality, is_abnormal, filename, seed = sample_specs[case_name]
    folder = "Abnormal" if is_abnormal else "Normal"
    candidate_path = SYNTHETIC_DATA_DIR / folder / filename
    if candidate_path.exists():
        with Image.open(candidate_path) as im:
            return im.convert("RGB"), modality

    rng = np.random.default_rng(seed)
    return generate_synthetic_scan(modality=modality, is_abnormal=is_abnormal, rng=rng), modality


def _plot_confidence_gauge(prob_normal: float, prob_abnormal: float) -> plt.Figure:
    """Render a clean horizontal clinical risk & confidence gauge figure."""
    fig, ax = plt.subplots(figsize=(7.5, 1.85))
    pct_abn = prob_abnormal * 100.0

    # Risk zones background
    low_end = RISK_THRESHOLDS["low_max"] * 100.0
    mod_end = RISK_THRESHOLDS["moderate_max"] * 100.0
    ax.axvspan(0, low_end, color="#DCFCE7", alpha=0.9, label="Low Risk (<30%)")
    ax.axvspan(low_end, mod_end, color="#FEF3C7", alpha=0.9, label="Moderate (30–65%)")
    ax.axvspan(mod_end, 100, color="#FEE2E2", alpha=0.9, label="High Suspicion (>65%)")

    bar_color = "#0D9488" if pct_abn < low_end else "#D97706" if pct_abn < mod_end else "#DC2626"
    ax.barh([0], [pct_abn], height=0.45, color=bar_color, edgecolor="#0F172A", linewidth=1.2)
    ax.axvline(pct_abn, color="#0F172A", linestyle="--", linewidth=1.6)
    ax.text(
        min(max(pct_abn, 4.0), 92.0),
        0.34,
        f"Pathology Risk: {pct_abn:.1f}% | Normal: {prob_normal * 100:.1f}%",
        fontsize=9.5,
        fontweight="bold",
        color="#0F172A",
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.7)
    ax.set_yticks([])
    ax.set_xlabel("Predicted Pathology Probability (%)", fontsize=9.5)
    ax.legend(loc="lower right", ncol=3, fontsize=8, frameon=True)
    fig.tight_layout()
    return fig


def render_scanner_tab(model, metadata: dict[str, Any], device, selected_modality_mode: str, colormap_name: str) -> None:
    """Render Tab 1: Live Diagnostic & Grad-CAM Scanner."""
    st.subheader("Live Diagnostic & Grad-CAM Scanner")
    st.markdown(
        "Upload any Chest X-Ray or Brain MRI scan, or select a built-in diagnostic sample case, "
        "to generate real-time CNN classification, **Grad-CAM** spatial localization heatmaps, "
        "and a structured clinical radiology report."
    )

    ctrl_col1, ctrl_col2 = st.columns([1.2, 1.0])
    with ctrl_col1:
        source_mode = st.radio(
            "Select Scan Input Source",
            options=["Built-in Sample Cases", "Upload Custom X-Ray / MRI"],
            horizontal=True,
        )

    scan_image: Image.Image | None = None
    inferred_modality = "Chest X-Ray"
    study_source_label = ""

    if source_mode == "Built-in Sample Cases":
        with ctrl_col1:
            sample_choice = st.selectbox(
                "Choose Sample Diagnostic Case",
                options=[
                    "Chest X-Ray — Abnormal (Opacity) Sample",
                    "Chest X-Ray — Normal Sample",
                    "Brain MRI — Abnormal (Lesion) Sample",
                    "Brain MRI — Normal Sample",
                ],
            )
        scan_image, inferred_modality = _load_sample_case(sample_choice)
        study_source_label = sample_choice
    else:
        with ctrl_col1:
            uploaded_file = st.file_uploader(
                "Upload Medical Image (PNG / JPG / JPEG)",
                type=["png", "jpg", "jpeg"],
            )
        if uploaded_file is not None:
            with Image.open(uploaded_file) as uploaded_pil:
                scan_image = uploaded_pil.convert("RGB")
            inferred_modality = infer_modality_from_path(uploaded_file.name)
            if "chest" not in uploaded_file.name.lower() and "brain" not in uploaded_file.name.lower():
                inferred_modality = infer_modality_from_image(scan_image)
            study_source_label = uploaded_file.name

    with ctrl_col2:
        overlay_alpha = st.slider(
            "Grad-CAM Overlay Opacity",
            min_value=0.0,
            max_value=0.90,
            value=0.45,
            step=0.05,
        )
        st.caption(
            "Adjust opacity to inspect underlying anatomical margins (`0.0`) or highlight "
            "high-gradient pathology regions (`0.45–0.75`)."
        )

    if scan_image is None:
        st.info("Upload a Chest X-Ray or Brain MRI image above, or switch to **Built-in Sample Cases** to inspect a scan.")
        return

    active_modality = inferred_modality if selected_modality_mode == "Auto-Detect" else selected_modality_mode
    resized_scan = scan_image.resize(IMAGE_SIZE, resample=Image.Resampling.BILINEAR)
    input_tensor = preprocess_pil_image(resized_scan).to(device)

    with GradCAM(model) as gradcam:
        cam_out = gradcam.generate(input_tensor=input_tensor, output_size=IMAGE_SIZE)

    heatmap = cam_out["heatmap"]
    pred_class = cam_out["predicted_class"]
    prob_normal = cam_out["prob_normal"]
    prob_abnormal = cam_out["prob_abnormal"]
    confidence = max(prob_normal, prob_abnormal)

    heatmap_rgb = heatmap_to_rgb_image(heatmap, colormap_name=colormap_name)
    overlay_img = create_gradcam_overlay(
        resized_scan,
        heatmap,
        alpha=overlay_alpha,
        colormap_name=colormap_name,
    )
    localization = analyze_heatmap_localization(heatmap, modality=active_modality)
    report = generate_clinical_report(
        predicted_class=pred_class,
        prob_normal=prob_normal,
        prob_abnormal=prob_abnormal,
        modality=active_modality,
        localization=localization,
        architecture=metadata.get("architecture", "resnet18"),
    )

    st.divider()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Predicted Class", "Abnormal" if pred_class == 1 else "Normal")
    k2.metric("Model Confidence", f"{confidence * 100:.1f}%")
    k3.metric("Pathology Probability", f"{prob_abnormal * 100:.1f}%")
    k4.metric("Active Modality", active_modality)

    risk_info = report["risk_stratification"]
    if risk_info["severity_level"] == "high":
        st.error(f"**{risk_info['tier']}** — {risk_info['urgency']} | Peak Focus: **{localization['anatomical_region']}**")
    elif risk_info["severity_level"] == "moderate":
        st.warning(f"**{risk_info['tier']}** — {risk_info['urgency']} | Peak Focus: **{localization['anatomical_region']}**")
    else:
        st.success(f"**{risk_info['tier']}** — {risk_info['urgency']} | Baseline Focus: **{localization['anatomical_region']}**")

    img_col1, img_col2, img_col3 = st.columns(3)
    with img_col1:
        st.markdown("**1. Original Input Scan (224×224)**")
        st.image(resized_scan, width="stretch")
        st.caption(f"Source: {study_source_label}")

    with img_col2:
        st.markdown(f"**2. Grad-CAM Heatmap (`{colormap_name}`)**")
        st.image(heatmap_rgb, width="stretch")
        st.caption(
            f"Peak Activation: {localization['quadrant']} "
            f"(x={localization['peak_xy_normalized'][0]:.2f}, y={localization['peak_xy_normalized'][1]:.2f})"
        )

    with img_col3:
        st.markdown(f"**3. Explainable Overlay (Opacity: {overlay_alpha:.2f})**")
        st.image(overlay_img, width="stretch")
        st.caption(f"High-attention area (>=0.50): {localization['activation_coverage_pct']:.1f}% of scan")

    st.markdown("#### Diagnostic Confidence & Risk Stratification Gauge")
    gauge_fig = _plot_confidence_gauge(prob_normal=prob_normal, prob_abnormal=prob_abnormal)
    st.pyplot(gauge_fig, width="stretch")
    plt.close(gauge_fig)

    st.divider()
    st.markdown(report["formatted_markdown"])

    st.download_button(
        label="Download Structured Clinical Report (.md)",
        data=report["formatted_markdown"],
        file_name=f"{report['study_id']}_radiology_report.md",
        mime="text/markdown",
        type="primary",
    )


def render_performance_tab(eval_results: dict[str, Any]) -> None:
    """Render Tab 2: Model Performance & Evaluation."""
    st.subheader("Model Performance & Untouched Test Evaluation")
    st.markdown(
        f"Evaluated **{eval_results['architecture'].upper()}** on **{eval_results['test_samples']}** "
        f"held-out test scans (Train: {eval_results['train_samples']} | Validation: {eval_results['val_samples']} | "
        f"Best Epoch: {eval_results['best_epoch']})."
    )

    tm = eval_results["test_metrics"]
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Test Accuracy", f"{tm['accuracy'] * 100:.2f}%")
    m2.metric("Precision", f"{tm['precision'] * 100:.2f}%")
    m3.metric("Recall (Sensitivity)", f"{tm['recall'] * 100:.2f}%")
    m4.metric("F1-Score", f"{tm['f1_score'] * 100:.2f}%")
    m5.metric("ROC-AUC", f"{tm['roc_auc']:.4f}")

    per_modality = eval_results.get("per_modality_metrics", {})
    if per_modality:
        st.markdown("#### Per-Modality Test Breakdown")
        rows = []
        for mod_name, stats in per_modality.items():
            rows.append(
                {
                    "Modality": mod_name,
                    "Test Scans": stats["count"],
                    "Accuracy": f"{stats['accuracy'] * 100:.2f}%",
                    "Precision": f"{stats['precision'] * 100:.2f}%",
                    "Recall": f"{stats['recall'] * 100:.2f}%",
                    "F1-Score": f"{stats['f1_score'] * 100:.2f}%",
                    "ROC-AUC": f"{stats['roc_auc']:.4f}",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Training & Validation Learning Curves")
    st.image(str(OUTPUTS_DIR / "training_curves.png"), width="stretch")

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### Test Confusion Matrix")
        st.image(str(OUTPUTS_DIR / "confusion_matrix.png"), width="stretch")
    with c_right:
        st.markdown("#### Test ROC-AUC Curve")
        st.image(str(OUTPUTS_DIR / "roc_curve.png"), width="stretch")

    st.divider()
    st.markdown("#### Sample Grad-CAM Explainability Grid (Held-Out Test Scans)")
    st.image(str(OUTPUTS_DIR / "gradcam_comparison_grid.png"), width="stretch")


def render_explorer_tab(eda_summary: dict[str, Any], metadata: dict[str, Any]) -> None:
    """Render Tab 3: Dataset & Architecture Explorer."""
    st.subheader("Dataset & Architecture Explorer")
    st.markdown(f"**Active Dataset Source:** {eda_summary.get('dataset_source', 'N/A')}")

    splits = eda_summary["splits"]
    class_counts = eda_summary["class_counts"]

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Scans", f"{eda_summary['total_images']:,}")
    s2.metric("Normal Scans", f"{class_counts['Normal']:,}")
    s3.metric("Abnormal Scans", f"{class_counts['Abnormal']:,}")
    s4.metric("Train / Val / Test", f"{splits['train']} / {splits['val']} / {splits['test']}")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Class & Modality Distribution")
        st.image(str(OUTPUTS_DIR / "class_distribution.png"), width="stretch")
    with col2:
        st.markdown("#### Representative Sample Scans (224×224)")
        st.image(str(OUTPUTS_DIR / "sample_scans_grid.png"), width="stretch")

    st.divider()
    st.subheader("ResNet + Grad-CAM Explainability Architecture")
    arch_col, pipe_col = st.columns(2)

    with arch_col:
        st.markdown(
            f"""
            **Backbone & Custom Classification Head**
            - **Backbone:** `{metadata.get('architecture', 'resnet18')}` (Pretrained weights loaded: `{metadata.get('used_pretrained_weights', False)}`)
            - **Input Tensor:** `(Batch, 3, 224, 224)` normalized with ImageNet channel statistics
            - **Feature Extractor:** Residual convolutional stages `conv1` → `layer1` → `layer2` → `layer3` → `layer4` (512 feature maps at `7×7` spatial resolution)
            - **Custom Head:** `Dropout(0.30)` → `Linear(in_features, 256)` → `ReLU` → `Dropout(0.20)` → `Linear(256, 2)`
            - **Parameters:** `{metadata.get('trainable_parameters', 0):,}` trainable / `{metadata.get('total_parameters', 0):,}` total
            """
        )

    with pipe_col:
        st.markdown(
            """
            **Dependency-Free Grad-CAM Explainability Pipeline**
            1. **Forward Hook (`layer4`):** Captures `7×7×512` spatial feature activations during the diagnostic forward pass.
            2. **Backward Hook (`layer4`):** Captures class-specific gradients flowing back from the target class logit.
            3. **Global Average Pooling:** Averages gradients across the `7×7` spatial grid to weight each channel's importance.
            4. **ReLU & Bilinear Upsampling:** Suppresses negative evidence, upsamples to `224×224`, normalizes to `[0, 1]`, and alpha-blends with PIL + Matplotlib colormaps (zero OpenCV binary dependencies).
            5. **Clinical Report Mapping:** Maps peak Grad-CAM coordinates to Chest X-Ray or Brain MRI anatomical zones.
            """
        )


def main() -> None:
    """Launch the 3-tab RadiaSense Streamlit diagnostic dashboard."""
    if not check_artifacts_ready():
        st.stop()

    model, metadata, device = get_loaded_model()
    eval_results = load_json_file(str(EVAL_RESULTS_FILE))
    eda_summary = load_json_file(str(EDA_SUMMARY_FILE))

    st.title("🩺 RadiaSense — Explainable Diagnostic Imaging Assistant")
    st.caption("ResNet Transfer Learning + Grad-CAM Spatial Explainability for Chest X-Ray & Brain MRI")

    with st.sidebar:
        st.header("RadiaSense Controls")
        selected_modality_mode = st.selectbox(
            "Scan Modality Context",
            options=["Auto-Detect", "Chest X-Ray", "Brain MRI"],
            index=0,
        )
        colormap_name = st.selectbox(
            "Grad-CAM Colormap",
            options=["jet", "inferno", "viridis", "magma"],
            index=0,
        )
        st.divider()
        tm = eval_results["test_metrics"]
        st.markdown(
            f"**Model:** `{eval_results['architecture'].upper()}`  \n"
            f"**Compute Device:** `{device}`  \n"
            f"**Test Accuracy:** `{tm['accuracy'] * 100:.2f}%`  \n"
            f"**Test ROC-AUC:** `{tm['roc_auc']:.4f}`"
        )
        st.divider()
        st.warning(CLINICAL_DISCLAIMER)

    tab1, tab2, tab3 = st.tabs(
        [
            "🔬 Live Diagnostic & Grad-CAM Scanner",
            "📊 Model Performance & Evaluation",
            "🧬 Dataset & Architecture Explorer",
        ]
    )

    with tab1:
        render_scanner_tab(
            model=model,
            metadata=metadata,
            device=device,
            selected_modality_mode=selected_modality_mode,
            colormap_name=colormap_name,
        )

    with tab2:
        render_performance_tab(eval_results=eval_results)

    with tab3:
        render_explorer_tab(eda_summary=eda_summary, metadata=metadata)


if __name__ == "__main__":
    main()
