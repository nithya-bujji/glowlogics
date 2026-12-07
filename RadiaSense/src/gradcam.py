"""Dependency-free PyTorch Grad-CAM explainability and spatial localization utilities."""

from __future__ import annotations

from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.config import IMAGE_SIZE


class GradCAM:
    """Gradient-weighted Class Activation Mapping (Grad-CAM) targeting ResNet `layer4`."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else self._resolve_target_layer(model)
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles: list[Any] = []
        self._register_hooks()

    @staticmethod
    def _resolve_target_layer(model: nn.Module) -> nn.Module:
        """Select the final convolutional block `layer4` for spatial activation mapping."""
        if hasattr(model, "layer4"):
            return model.layer4
        raise ValueError("Model does not expose a `layer4` module; provide `target_layer` explicitly.")

    def _register_hooks(self) -> None:
        """Attach forward and backward hooks to capture activations and gradients."""

        def _forward_hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            self.activations = output.detach()

        def _backward_hook(
            _module: nn.Module,
            _grad_input: tuple[torch.Tensor | None, ...],
            grad_output: tuple[torch.Tensor | None, ...],
        ) -> None:
            if grad_output and grad_output[0] is not None:
                self.gradients = grad_output[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(_forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(_backward_hook))

    def remove_hooks(self) -> None:
        """Detach registered PyTorch hooks cleanly."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> GradCAM:
        return self

    def __exit__(self, *_args: object) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
        output_size: tuple[int, int] = IMAGE_SIZE,
    ) -> dict[str, Any]:
        """Compute normalized Grad-CAM heatmap and prediction probabilities for a single scan.

        Args:
            input_tensor: Preprocessed tensor of shape (1, 3, H, W).
            target_class: Class index to explain; defaults to predicted class.
            output_size: Upsampled spatial resolution (W, H) / (H, W) for heatmap.
        """
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError(f"Expected input_tensor shape (1, C, H, W), got {tuple(input_tensor.shape)}.")

        device = next(self.model.parameters()).device
        was_training = self.model.training
        self.model.eval()

        # Ensure target_layer parameters can pass gradients even if model was loaded frozen
        prev_req_grad = [p.requires_grad for p in self.target_layer.parameters()]
        for p in self.target_layer.parameters():
            p.requires_grad_(True)

        x = input_tensor.to(device).clone().detach().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        with torch.enable_grad():
            logits = self.model(x)
            probs = F.softmax(logits, dim=1)
            pred_idx = int(torch.argmax(probs, dim=1).item())
            explain_idx = pred_idx if target_class is None else int(target_class)

            score = logits[0, explain_idx]
            score.backward()

        for p, prev in zip(self.target_layer.parameters(), prev_req_grad):
            p.requires_grad_(prev)
        if was_training:
            self.model.train()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients from target layer.")

        # Global-average pool gradients across spatial dimensions -> channel weights (1, C, 1, 1)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        target_h, target_w = output_size[1], output_size[0]
        cam_upsampled = F.interpolate(cam, size=(target_h, target_w), mode="bilinear", align_corners=False)
        heatmap = cam_upsampled.squeeze().cpu().numpy().astype(np.float32)

        cam_min = float(heatmap.min())
        cam_max = float(heatmap.max())
        if cam_max - cam_min > 1e-8:
            heatmap = (heatmap - cam_min) / (cam_max - cam_min)
        else:
            heatmap = np.zeros_like(heatmap, dtype=np.float32)

        probs_np = probs.squeeze(0).detach().cpu().numpy()
        return {
            "heatmap": heatmap,
            "predicted_class": pred_idx,
            "explained_class": explain_idx,
            "probabilities": probs_np.tolist(),
            "prob_normal": float(probs_np[0]),
            "prob_abnormal": float(probs_np[1]),
        }


def analyze_heatmap_localization(heatmap: np.ndarray, modality: str) -> dict[str, Any]:
    """Extract peak coordinates, quadrant, and modality-aware anatomical region from Grad-CAM."""
    h, w = heatmap.shape
    peak_y_idx, peak_x_idx = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)

    norm_x = float(peak_x_idx) / max(w - 1, 1)
    norm_y = float(peak_y_idx) / max(h - 1, 1)

    if 0.38 <= norm_x <= 0.62 and 0.38 <= norm_y <= 0.62:
        quadrant = "Central"
    else:
        v_part = "Upper" if norm_y < 0.5 else "Lower"
        h_part = "Left" if norm_x < 0.5 else "Right"
        quadrant = f"{v_part}-{h_part}"

    if modality == "Chest X-Ray":
        region_map = {
            "Upper-Left": "Right Upper Lung Zone (Radiographic Left View)",
            "Upper-Right": "Left Upper Lung Zone (Radiographic Right View)",
            "Lower-Left": "Right Mid/Lower Lung Zone (Radiographic Left View)",
            "Lower-Right": "Left Mid/Lower Lung Zone (Radiographic Right View)",
            "Central": "Mediastinal / Central Hilar Region",
        }
    else:
        region_map = {
            "Upper-Left": "Right Frontal / Anterior Parenchymal Region",
            "Upper-Right": "Left Frontal / Anterior Parenchymal Region",
            "Lower-Left": "Right Parietal-Occipital Region",
            "Lower-Right": "Left Parietal-Occipital Region",
            "Central": "Deep Periventricular / Midline Region",
        }

    focused_pct = float((heatmap >= 0.50).mean() * 100.0)
    peak_intensity = float(heatmap[peak_y_idx, peak_x_idx])

    return {
        "quadrant": quadrant,
        "anatomical_region": region_map.get(quadrant, quadrant),
        "peak_xy_normalized": (round(norm_x, 3), round(norm_y, 3)),
        "peak_intensity": round(peak_intensity, 3),
        "activation_coverage_pct": round(focused_pct, 1),
    }


def heatmap_to_rgb_image(heatmap: np.ndarray, colormap_name: str = "jet") -> Image.Image:
    """Convert a normalized [0, 1] 2D heatmap into a colorized RGB PIL Image via Matplotlib."""
    clipped = np.clip(heatmap, 0.0, 1.0)
    cmap = matplotlib.colormaps[colormap_name]
    rgba = cmap(clipped)
    rgb_uint8 = (rgba[:, :, :3] * 255.0).astype(np.uint8)
    return Image.fromarray(rgb_uint8)


def create_gradcam_overlay(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "jet",
) -> Image.Image:
    """Blend original RGB scan with colorized Grad-CAM heatmap using PIL/NumPy (no OpenCV)."""
    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
    base_rgb = original_image.convert("RGB")
    heatmap_rgb = heatmap_to_rgb_image(heatmap, colormap_name=colormap_name)

    if heatmap_rgb.size != base_rgb.size:
        heatmap_rgb = heatmap_rgb.resize(base_rgb.size, resample=Image.Resampling.BILINEAR)

    return Image.blend(base_rgb, heatmap_rgb, alpha=alpha_clamped)
