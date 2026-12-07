"""Automated structured clinical radiology report generator for RadiaSense."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from src.config import CLASS_NAMES, MODALITY_CONFIG, RISK_THRESHOLDS

CLINICAL_DISCLAIMER = (
    "CLINICAL DISCLAIMER: RadiaSense is an AI research and educational decision-support "
    "prototype. Outputs, Grad-CAM localization maps, and structured reports are NOT cleared "
    "for primary clinical diagnosis, triage, or treatment decisions, and must never replace "
    "evaluation by a board-certified radiologist or qualified physician."
)


def stratify_clinical_risk(prob_abnormal: float) -> dict[str, str]:
    """Map predicted pathology probability to clinical risk tier and recommended action."""
    p = float(prob_abnormal)
    if p < RISK_THRESHOLDS["low_max"]:
        return {
            "tier": "Low Risk / Baseline Normal",
            "urgency": "Routine Review",
            "severity_level": "low",
            "guidance": (
                "No focal abnormality flagged by the neural network. Retain within standard "
                "radiology reporting workflow and correlate with patient clinical history."
            ),
        }
    if p < RISK_THRESHOLDS["moderate_max"]:
        return {
            "tier": "Moderate Suspicion / Indeterminate",
            "urgency": "Priority Radiologist Correlation",
            "severity_level": "moderate",
            "guidance": (
                "Borderline or subtle regional activation observed. Recommend targeted "
                "radiologist review of the highlighted Grad-CAM region and clinical correlation."
            ),
        }
    return {
        "tier": "High Suspicion / Pathology Flagged",
        "urgency": "Expedited Radiologist Review",
        "severity_level": "high",
        "guidance": (
            "Strong focal pathology signal detected. Recommend expedited confirmation by a "
            "radiologist, comparison with prior imaging studies, and follow-up diagnostic workup."
        ),
    }


def generate_clinical_report(
    predicted_class: int,
    prob_normal: float,
    prob_abnormal: float,
    modality: str,
    localization: dict[str, Any],
    architecture: str = "resnet18",
    study_id: str | None = None,
) -> dict[str, Any]:
    """Generate a structured clinical radiology report with Grad-CAM spatial findings."""
    mod_key = modality if modality in MODALITY_CONFIG else "Chest X-Ray"
    mod_meta = MODALITY_CONFIG[mod_key]

    pred_label = CLASS_NAMES[int(predicted_class)]
    confidence = max(float(prob_normal), float(prob_abnormal))
    risk = stratify_clinical_risk(prob_abnormal)
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    resolved_study_id = study_id or f"RS-{mod_meta['short_code']}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"

    region = localization.get("anatomical_region", "Unspecified Region")
    quadrant = localization.get("quadrant", "Central")
    peak_xy = localization.get("peak_xy_normalized", (0.5, 0.5))
    coverage_pct = float(localization.get("activation_coverage_pct", 0.0))

    if int(predicted_class) == 1:
        impression = (
            f"ABNORMAL — {mod_meta['abnormal_prefix']} {region} "
            f"(Pathology Probability: {prob_abnormal * 100:.1f}%)."
        )
        findings = [
            f"Primary Signal: Model predicts '{pred_label}' with {confidence * 100:.1f}% confidence.",
            f"Grad-CAM Spatial Focus: Peak neural activation localized to {region} "
            f"({quadrant} quadrant; normalized coordinates x={peak_xy[0]:.2f}, y={peak_xy[1]:.2f}).",
            f"Activation Extent: High-attention Grad-CAM region (>=0.50 intensity) spans "
            f"{coverage_pct:.1f}% of the 224x224 imaging field.",
            "Recommendation: Visually inspect the blended Grad-CAM overlay alongside the unannotated "
            "original scan to verify focal lesion margins.",
        ]
    else:
        impression = (
            f"NORMAL — No high-confidence focal pathology detected on {mod_key} "
            f"(Normal Confidence: {prob_normal * 100:.1f}%)."
        )
        findings = [
            f"Primary Signal: {mod_meta['normal_summary']}",
            f"Grad-CAM Spatial Baseline: Diffuse/background attention centered near {region} "
            f"({quadrant} quadrant; normalized coordinates x={peak_xy[0]:.2f}, y={peak_xy[1]:.2f}).",
            f"Activation Extent: Region >=0.50 intensity covers {coverage_pct:.1f}% of the field, "
            f"with low pathology probability ({prob_abnormal * 100:.1f}%).",
        ]

    findings_bullets = "\n".join(f"- {item}" for item in findings)
    formatted_markdown = f"""### RadiaSense Structured Radiology Decision-Support Report

**Study ID:** `{resolved_study_id}`  
**Generated:** {timestamp_utc}  
**Modality:** {mod_key} — *{mod_meta['anatomy']}*  
**Explainability Engine:** {architecture.upper()} + Grad-CAM (`layer4`)

---

#### 1. Diagnostic Impression
**{impression}**

#### 2. Confidence & Risk Stratification
- **Predicted Classification:** `{pred_label}`
- **Model Confidence:** `{confidence * 100:.1f}%` (`P(Normal) = {prob_normal * 100:.1f}%`, `P(Abnormal) = {prob_abnormal * 100:.1f}%`)
- **Risk Stratification Tier:** `{risk['tier']}`
- **Review Priority:** `{risk['urgency']}`

#### 3. Findings & Grad-CAM Localization Summary
{findings_bullets}

#### 4. Suggested Workflow Next Steps
{risk['guidance']}

---

> {CLINICAL_DISCLAIMER}
"""

    return {
        "study_id": resolved_study_id,
        "timestamp_utc": timestamp_utc,
        "modality": mod_key,
        "anatomy": mod_meta["anatomy"],
        "predicted_class": int(predicted_class),
        "predicted_label": pred_label,
        "confidence": round(confidence, 4),
        "prob_normal": round(float(prob_normal), 4),
        "prob_abnormal": round(float(prob_abnormal), 4),
        "risk_stratification": risk,
        "impression": impression,
        "findings": findings,
        "localization": localization,
        "disclaimer": CLINICAL_DISCLAIMER,
        "formatted_markdown": formatted_markdown,
    }
