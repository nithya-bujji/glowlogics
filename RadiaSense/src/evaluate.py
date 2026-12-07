"""Model evaluation metrics, diagnostic charts, and Grad-CAM comparison grids for RadiaSense."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from src.config import (
    CONFUSION_MATRIX_PLOT,
    EVALUATION_RESULTS_PATH,
    GRADCAM_GRID_PLOT,
    MODALITIES,
    OUTPUTS_DIR,
    ROC_CURVE_PLOT,
    TRAINING_CURVES_PLOT,
)
from src.data_loader import preprocess_pil_image
from src.gradcam import GradCAM, create_gradcam_overlay, heatmap_to_rgb_image


@torch.no_grad()
def evaluate_model_on_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Run inference on a DataLoader and compute classification & ROC-AUC metrics."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    y_prob: list[float] = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        logits = model(inputs)
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        y_true.extend(targets.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        y_prob.extend(probs[:, 1].cpu().numpy().tolist())

    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0

    metrics = {
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm.tolist(),
        "support": {
            "Normal": int((y_true_arr == 0).sum()),
            "Abnormal": int((y_true_arr == 1).sum()),
            "Total": int(len(y_true_arr)),
        },
    }

    return {
        "metrics": metrics,
        "y_true": y_true_arr,
        "y_pred": y_pred_arr,
        "y_prob": y_prob_arr,
        "cm": cm,
    }


def evaluate_per_modality(
    test_samples: list[tuple[str, int, str]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Break down test accuracy, F1, and ROC-AUC across Chest X-Ray and Brain MRI."""
    breakdown: dict[str, dict[str, Any]] = {}
    sample_modalities = np.array([s[2] for s in test_samples])

    for mod in MODALITIES:
        mask = sample_modalities == mod
        if not np.any(mask):
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        ypr = y_prob[mask]
        auc = float(roc_auc_score(yt, ypr)) if len(np.unique(yt)) > 1 else 0.0
        breakdown[mod] = {
            "count": int(mask.sum()),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "f1_score": round(float(f1_score(yt, yp, zero_division=0)), 4),
            "roc_auc": round(auc, 4),
        }
    return breakdown


def plot_training_curves(history: dict[str, list[float]], output_path: Path) -> None:
    """Save side-by-side training/validation Loss and Accuracy curves."""
    sns.set_theme(style="whitegrid")
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    axes[0].plot(epochs, history["train_loss"], marker="o", linewidth=2.2, color="#2563EB", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", linewidth=2.2, color="#F97316", label="Validation Loss")
    axes[0].set_title("Training vs. Validation Loss", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    axes[1].plot(
        epochs,
        [a * 100.0 for a in history["train_acc"]],
        marker="o",
        linewidth=2.2,
        color="#0D9488",
        label="Train Accuracy",
    )
    axes[1].plot(
        epochs,
        [a * 100.0 for a in history["val_acc"]],
        marker="s",
        linewidth=2.2,
        color="#7C3AED",
        label="Validation Accuracy",
    )
    axes[1].set_title("Training vs. Validation Accuracy", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 105)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    """Save high-resolution Confusion Matrix heatmap with counts and percentages."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    total = max(int(cm.sum()), 1)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm[i, j] / total * 100:.1f}%)"

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Normal (0)", "Abnormal (1)"],
        yticklabels=["Normal (0)", "Abnormal (1)"],
        linewidths=1.2,
        linecolor="#E2E8F0",
        ax=ax,
    )
    ax.set_xlabel("Predicted Diagnosis", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Diagnosis", fontsize=11, fontweight="bold")
    ax.set_title("Test Set Confusion Matrix", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, roc_auc: float, output_path: Path) -> None:
    """Save ROC-AUC curve plot on untouched test split."""
    sns.set_theme(style="whitegrid")
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot(fpr, tpr, color="#2563EB", linewidth=2.5, label=f"RadiaSense ResNet-18 (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.6, label="Random Baseline (AUC = 0.50)")
    ax.fill_between(fpr, tpr, alpha=0.12, color="#2563EB")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.04])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax.set_title("Receiver Operating Characteristic (ROC) Curve", fontsize=12.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_gradcam_comparison_grid(
    model: nn.Module,
    test_samples: list[tuple[str, int, str]],
    device: torch.device,
    output_path: Path,
) -> None:
    """Generate 4x3 Grad-CAM comparison grid (Original | Heatmap | Overlay) across modalities."""
    selected: list[tuple[str, int, str]] = []
    targets = [
        ("Chest X-Ray", 0),
        ("Chest X-Ray", 1),
        ("Brain MRI", 0),
        ("Brain MRI", 1),
    ]
    for mod, lbl in targets:
        match = next((s for s in test_samples if s[2] == mod and s[1] == lbl), None)
        if match is not None:
            selected.append(match)

    if len(selected) < 4:
        for s in test_samples:
            if s not in selected:
                selected.append(s)
            if len(selected) == 4:
                break

    fig, axes = plt.subplots(len(selected), 3, figsize=(10.5, 3.2 * len(selected)))
    if len(selected) == 1:
        axes = np.expand_dims(axes, axis=0)

    with GradCAM(model) as gradcam:
        for row_idx, (path_str, true_lbl, mod) in enumerate(selected):
            with Image.open(path_str) as im:
                orig_img = im.convert("RGB")
            input_tensor = preprocess_pil_image(orig_img).to(device)
            cam_result = gradcam.generate(input_tensor)
            heatmap = cam_result["heatmap"]
            pred_lbl = cam_result["predicted_class"]
            prob_abn = cam_result["prob_abnormal"]

            heatmap_rgb = heatmap_to_rgb_image(heatmap, colormap_name="jet")
            overlay_img = create_gradcam_overlay(orig_img, heatmap, alpha=0.45, colormap_name="jet")

            true_str = "Abnormal" if true_lbl == 1 else "Normal"
            pred_str = "Abnormal" if pred_lbl == 1 else "Normal"

            axes[row_idx, 0].imshow(orig_img)
            axes[row_idx, 0].set_title(f"{mod} | True: {true_str}", fontsize=10, fontweight="bold")
            axes[row_idx, 0].axis("off")

            axes[row_idx, 1].imshow(heatmap_rgb)
            axes[row_idx, 1].set_title("Grad-CAM Heatmap (layer4)", fontsize=10, fontweight="bold")
            axes[row_idx, 1].axis("off")

            axes[row_idx, 2].imshow(overlay_img)
            axes[row_idx, 2].set_title(
                f"Overlay | Pred: {pred_str} ({prob_abn * 100:.1f}% Abn)",
                fontsize=10,
                fontweight="bold",
            )
            axes[row_idx, 2].axis("off")

    fig.suptitle("RadiaSense Grad-CAM Explainability Grid on Untouched Test Scans", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_full_evaluation(
    model: nn.Module,
    test_loader: DataLoader,
    test_samples: list[tuple[str, int, str]],
    history: dict[str, list[float]],
    device: torch.device,
    metadata: dict[str, Any],
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, Any]:
    """Evaluate trained model on test set, save plots, and export evaluation_results.json."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    eval_out = evaluate_model_on_loader(model=model, loader=test_loader, device=device)
    metrics = eval_out["metrics"]
    per_modality = evaluate_per_modality(
        test_samples=test_samples,
        y_true=eval_out["y_true"],
        y_pred=eval_out["y_pred"],
        y_prob=eval_out["y_prob"],
    )

    plot_training_curves(history, outputs_dir / TRAINING_CURVES_PLOT.name)
    plot_confusion_matrix(eval_out["cm"], outputs_dir / CONFUSION_MATRIX_PLOT.name)
    plot_roc_curve(
        eval_out["y_true"],
        eval_out["y_prob"],
        metrics["roc_auc"],
        outputs_dir / ROC_CURVE_PLOT.name,
    )
    plot_gradcam_comparison_grid(
        model=model,
        test_samples=test_samples,
        device=device,
        output_path=outputs_dir / GRADCAM_GRID_PLOT.name,
    )

    results_payload = {
        "architecture": metadata.get("architecture", "resnet18"),
        "used_pretrained_weights": metadata.get("used_pretrained_weights", False),
        "dataset_source": metadata.get("dataset_source", ""),
        "train_samples": metadata.get("train_samples", 0),
        "val_samples": metadata.get("val_samples", 0),
        "test_samples": metadata.get("test_samples", 0),
        "best_epoch": metadata.get("best_epoch", 0),
        "best_val_accuracy": metadata.get("best_val_accuracy", 0.0),
        "test_metrics": metrics,
        "per_modality_metrics": per_modality,
        "training_history": history,
    }

    with (outputs_dir / EVALUATION_RESULTS_PATH.name).open("w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    return results_payload
