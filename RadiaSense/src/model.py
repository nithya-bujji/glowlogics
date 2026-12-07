"""Transfer learning ResNet architecture, device handling, and checkpoint persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.error import URLError

import torch
import torch.nn as nn
from torchvision import models

from src.config import CLASS_NAMES, DEFAULT_ARCHITECTURE, MODEL_METADATA_PATH, MODEL_WEIGHTS_PATH, SUPPORTED_ARCHITECTURES


def get_device() -> torch.device:
    """Select CUDA GPU, Apple MPS, or CPU safely."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_backbone_freeze(model: nn.Module, freeze_backbone: bool = True) -> None:
    """Freeze early ResNet layers (conv1, bn1, layer1-layer3) while keeping layer4 & fc trainable.

    Keeping `layer4` unfrozen serves two purposes:
    1. Allows domain adaptation of high-level radiological feature maps.
    2. Guarantees non-zero gradients on `layer4` for Grad-CAM explainability.
    """
    trainable_prefixes = ("layer4", "fc")
    for name, param in model.named_parameters():
        if freeze_backbone:
            param.requires_grad = name.startswith(trainable_prefixes)
        else:
            param.requires_grad = True


def _build_classification_head(in_features: int, num_classes: int) -> nn.Sequential:
    """Construct custom clinical classification head replacing ResNet's final FC layer."""
    return nn.Sequential(
        nn.Dropout(p=0.30),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.20),
        nn.Linear(256, num_classes),
    )


def build_model(
    architecture: str = DEFAULT_ARCHITECTURE,
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = True,
    freeze_backbone: bool = True,
    device: torch.device | None = None,
) -> tuple[nn.Module, bool]:
    """Build ResNet-18 or ResNet-50 transfer learning classifier with safe offline fallback.

    Returns:
        (model, used_pretrained_weights)
    """
    arch = architecture.lower().strip()
    if arch not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Unsupported architecture '{architecture}'. Choose from {SUPPORTED_ARCHITECTURES}.")

    used_pretrained = False
    if arch == "resnet18":
        constructor = models.resnet18
        weights_enum = models.ResNet18_Weights.DEFAULT
    else:
        constructor = models.resnet50
        weights_enum = models.ResNet50_Weights.DEFAULT

    if pretrained:
        import socket

        prev_timeout = socket.getdefaulttimeout()
        try:
            socket.setdefaulttimeout(5.0)
            model = constructor(weights=weights_enum)
            used_pretrained = True
        except (URLError, OSError, RuntimeError, TimeoutError) as exc:
            print(
                f"[RadiaSense][Model] Pretrained ImageNet weights unavailable ({exc}). "
                "Initializing ResNet backbone with random weights and full layer training.",
                flush=True,
            )
            model = constructor(weights=None)
            used_pretrained = False
        finally:
            socket.setdefaulttimeout(prev_timeout)
    else:
        model = constructor(weights=None)

    in_features = model.fc.in_features
    model.fc = _build_classification_head(in_features=in_features, num_classes=num_classes)

    # Only freeze early layers when pretrained weights were actually loaded
    effective_freeze = bool(freeze_backbone and used_pretrained)
    set_backbone_freeze(model, freeze_backbone=effective_freeze)

    target_device = device or get_device()
    model = model.to(target_device)
    return model, used_pretrained


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count total and trainable parameters in the neural network."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_parameters": total, "trainable_parameters": trainable}


def save_checkpoint(
    model: nn.Module,
    weights_path: Path = MODEL_WEIGHTS_PATH,
    metadata: dict[str, Any] | None = None,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> None:
    """Persist PyTorch model weights and accompanying JSON metadata safely."""
    import json

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    meta = dict(metadata or {})
    meta.setdefault("architecture", DEFAULT_ARCHITECTURE)
    meta.setdefault("num_classes", len(CLASS_NAMES))
    meta.setdefault("class_names", CLASS_NAMES)

    checkpoint_payload = {
        "architecture": meta["architecture"],
        "num_classes": meta["num_classes"],
        "class_names": meta["class_names"],
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint_payload, weights_path)

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_checkpoint(
    weights_path: Path = MODEL_WEIGHTS_PATH,
    metadata_path: Path | None = MODEL_METADATA_PATH,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load saved RadiaSense ResNet weights and metadata into eval mode."""
    import json

    target_device = device or get_device()
    checkpoint = torch.load(weights_path, map_location=target_device, weights_only=True)

    architecture = checkpoint.get("architecture", DEFAULT_ARCHITECTURE)
    num_classes = int(checkpoint.get("num_classes", len(CLASS_NAMES)))

    model, _ = build_model(
        architecture=architecture,
        num_classes=num_classes,
        pretrained=False,
        freeze_backbone=False,
        device=target_device,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    metadata: dict[str, Any] = {
        "architecture": architecture,
        "num_classes": num_classes,
        "class_names": checkpoint.get("class_names", CLASS_NAMES),
    }
    if metadata_path is not None and metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata.update(json.load(f))

    return model, metadata
