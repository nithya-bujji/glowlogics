"""Automated unit and integration tests for the RadiaSense diagnostic imaging pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import CLASS_NAMES, IMAGE_SIZE
from src.data_loader import (
    create_dataloaders,
    generate_synthetic_dataset,
    generate_synthetic_scan,
    preprocess_pil_image,
)
from src.gradcam import (
    GradCAM,
    analyze_heatmap_localization,
    create_gradcam_overlay,
)
from src.model import build_model, load_checkpoint, save_checkpoint
from src.report_generator import CLINICAL_DISCLAIMER, generate_clinical_report, stratify_clinical_risk


def test_synthetic_scan_generation_is_deterministic_and_localized() -> None:
    """Synthetic Chest X-Ray & Brain MRI scans have expected size, RGB mode, and lesion contrast."""
    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)
    img_a = generate_synthetic_scan(modality="Chest X-Ray", is_abnormal=True, rng=rng_a)
    img_b = generate_synthetic_scan(modality="Chest X-Ray", is_abnormal=True, rng=rng_b)

    assert img_a.size == IMAGE_SIZE
    assert img_a.mode == "RGB"
    assert np.array_equal(np.asarray(img_a), np.asarray(img_b))

    mri_norm = generate_synthetic_scan(modality="Brain MRI", is_abnormal=False, rng=np.random.default_rng(7))
    mri_abn = generate_synthetic_scan(modality="Brain MRI", is_abnormal=True, rng=np.random.default_rng(7))
    assert mri_norm.size == IMAGE_SIZE
    assert mri_abn.size == IMAGE_SIZE
    assert not np.array_equal(np.asarray(mri_norm), np.asarray(mri_abn))


def test_dataset_and_dataloaders_produce_expected_shapes(tmp_path: Path) -> None:
    """create_dataloaders builds stratified splits returning (B, 3, 224, 224) image batches."""
    ds_dir = generate_synthetic_dataset(output_dir=tmp_path / "scans", samples_per_group=8, seed=42)
    bundle = create_dataloaders(dataset_dir=ds_dir, batch_size=4, random_state=42)

    assert len(bundle["records"]) == 32
    assert bundle["split_counts"]["train"] + bundle["split_counts"]["val"] + bundle["split_counts"]["test"] == 32

    batch_images, batch_labels = next(iter(bundle["train_loader"]))
    assert batch_images.shape == (4, 3, 224, 224)
    assert batch_labels.shape == (4,)
    assert set(batch_labels.numpy().tolist()).issubset({0, 1})


@pytest.mark.parametrize("architecture", ["resnet18", "resnet50"])
def test_model_forward_pass_output_dimensions(architecture: str) -> None:
    """ResNet transfer learning models accept (B, 3, 224, 224) and output (B, 2) logits."""
    device = torch.device("cpu")
    model, _ = build_model(
        architecture=architecture,
        num_classes=len(CLASS_NAMES),
        pretrained=False,
        freeze_backbone=False,
        device=device,
    )
    model.eval()
    dummy = torch.randn(2, 3, 224, 224, device=device)
    with torch.no_grad():
        logits = model(dummy)
    assert logits.shape == (2, 2)


def test_gradcam_heatmap_and_overlay_dimensions() -> None:
    """Grad-CAM produces normalized (224, 224) heatmaps, localization metadata, and RGB overlays."""
    device = torch.device("cpu")
    model, _ = build_model(architecture="resnet18", num_classes=2, pretrained=False, freeze_backbone=False, device=device)
    scan = generate_synthetic_scan(modality="Brain MRI", is_abnormal=True, rng=np.random.default_rng(12))
    input_tensor = preprocess_pil_image(scan).to(device)

    with GradCAM(model) as gradcam:
        cam_res = gradcam.generate(input_tensor=input_tensor, output_size=IMAGE_SIZE)

    heatmap = cam_res["heatmap"]
    assert heatmap.shape == (224, 224)
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0 + 1e-5
    assert cam_res["prob_normal"] + cam_res["prob_abnormal"] == pytest.approx(1.0, abs=1e-4)

    loc = analyze_heatmap_localization(heatmap, modality="Brain MRI")
    assert "quadrant" in loc and "anatomical_region" in loc
    assert 0.0 <= loc["activation_coverage_pct"] <= 100.0

    overlay = create_gradcam_overlay(scan, heatmap, alpha=0.45, colormap_name="jet")
    assert isinstance(overlay, Image.Image)
    assert overlay.size == IMAGE_SIZE
    assert overlay.mode == "RGB"


def test_clinical_report_generator_structure_and_risk_tiers() -> None:
    """Clinical report generator formats risk tiers, Grad-CAM findings, and disclaimers."""
    assert stratify_clinical_risk(0.12)["severity_level"] == "low"
    assert stratify_clinical_risk(0.48)["severity_level"] == "moderate"
    assert stratify_clinical_risk(0.89)["severity_level"] == "high"

    localization = {
        "quadrant": "Upper-Left",
        "anatomical_region": "Right Upper Lung Zone (Radiographic Left View)",
        "peak_xy_normalized": (0.28, 0.31),
        "peak_intensity": 0.99,
        "activation_coverage_pct": 14.5,
    }
    report = generate_clinical_report(
        predicted_class=1,
        prob_normal=0.07,
        prob_abnormal=0.93,
        modality="Chest X-Ray",
        localization=localization,
        architecture="resnet18",
        study_id="RS-TEST-001",
    )

    md = report["formatted_markdown"]
    assert "RS-TEST-001" in md
    assert "Diagnostic Impression" in md
    assert "Confidence & Risk Stratification" in md
    assert "Grad-CAM Localization Summary" in md
    assert "Right Upper Lung Zone" in md
    assert CLINICAL_DISCLAIMER in md


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path) -> None:
    """Saved ResNet checkpoints reload cleanly and reproduce identical inference outputs."""
    device = torch.device("cpu")
    model, _ = build_model(architecture="resnet18", num_classes=2, pretrained=False, freeze_backbone=False, device=device)
    model.eval()

    weights_path = tmp_path / "test_resnet18.pth"
    meta_path = tmp_path / "test_meta.json"
    save_checkpoint(
        model=model,
        weights_path=weights_path,
        metadata={"architecture": "resnet18", "best_val_accuracy": 0.96},
        metadata_path=meta_path,
    )

    loaded_model, loaded_meta = load_checkpoint(weights_path=weights_path, metadata_path=meta_path, device=device)
    assert loaded_meta["architecture"] == "resnet18"
    assert loaded_meta["best_val_accuracy"] == pytest.approx(0.96)

    sample_input = torch.randn(1, 3, 224, 224, device=device)
    with torch.no_grad():
        out_orig = model(sample_input)
        out_loaded = loaded_model(sample_input)

    assert torch.allclose(out_orig, out_loaded, atol=1e-6)
