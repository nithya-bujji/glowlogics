"""End-to-end CLI training pipeline for RadiaSense — Explainable Diagnostic Imaging Assistant."""

from __future__ import annotations

import copy
import random
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.config import (
    BATCH_SIZE,
    DEFAULT_ARCHITECTURE,
    LEARNING_RATE,
    MODEL_METADATA_PATH,
    MODEL_WEIGHTS_PATH,
    NUM_EPOCHS,
    OUTPUTS_DIR,
    RANDOM_STATE,
    WEIGHT_DECAY,
    ensure_directories,
)
from src.data_loader import create_dataloaders, run_dataset_eda
from src.evaluate import run_full_evaluation
from src.model import build_model, count_parameters, get_device, save_checkpoint


def set_seed(seed: int = RANDOM_STATE) -> None:
    """Fix random seeds for reproducible PyTorch, NumPy, and Python execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch and return (average_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = inputs.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = torch.argmax(outputs, dim=1)
        correct += int((preds == targets).sum().item())
        total += batch_size

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate model on validation DataLoader and return (average_loss, accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        batch_size = inputs.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = torch.argmax(outputs, dim=1)
        correct += int((preds == targets).sum().item())
        total += batch_size

    return running_loss / max(total, 1), correct / max(total, 1)


def main(
    architecture: str = DEFAULT_ARCHITECTURE,
    num_epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
) -> dict[str, Any]:
    """Execute data generation/loading, EDA, training, evaluation, and artifact saving."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    print("=" * 72)
    print("RadiaSense — Explainable Diagnostic Imaging Training Pipeline")
    print("=" * 72)

    ensure_directories()
    set_seed(RANDOM_STATE)
    device = get_device()
    print(f"[1/6] Initialized compute device: {device} | Seed: {RANDOM_STATE}")

    data_bundle = create_dataloaders(batch_size=batch_size, random_state=RANDOM_STATE)
    split_counts = data_bundle["split_counts"]
    print(f"[2/6] Dataset ready: {data_bundle['dataset_source']}")
    print(
        f"      Total scans: {len(data_bundle['records'])} | "
        f"Train: {split_counts['train']} | Val: {split_counts['val']} | Test: {split_counts['test']}"
    )

    eda_summary = run_dataset_eda(
        records=data_bundle["records"],
        dataset_source=data_bundle["dataset_source"],
        split_counts=split_counts,
        outputs_dir=OUTPUTS_DIR,
    )
    print(
        f"[3/6] Saved EDA charts & summary -> {OUTPUTS_DIR} "
        f"(Normal: {eda_summary['class_counts']['Normal']}, "
        f"Abnormal: {eda_summary['class_counts']['Abnormal']})"
    )

    model, used_pretrained = build_model(
        architecture=architecture,
        num_classes=2,
        pretrained=True,
        freeze_backbone=True,
        device=device,
    )
    param_stats = count_parameters(model)
    print(
        f"[4/6] Built {architecture} classifier (pretrained={used_pretrained}) | "
        f"Trainable params: {param_stats['trainable_parameters']:,} / {param_stats['total_parameters']:,}"
    )

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=learning_rate, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(num_epochs, 1))

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 1
    best_state_dict = copy.deepcopy(model.state_dict())

    print(f"[5/6] Training for {num_epochs} epochs...")
    for epoch in range(1, num_epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model=model,
            loader=data_bundle["train_loader"],
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_loss, val_acc = validate_one_epoch(
            model=model,
            loader=data_bundle["val_loader"],
            criterion=criterion,
            device=device,
        )
        scheduler.step()

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(val_acc, 4))

        if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

        print(
            f"      Epoch {epoch:02d}/{num_epochs:02d} | "
            f"Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc * 100:5.1f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc * 100:5.1f}%"
        )

    model.load_state_dict(best_state_dict)

    metadata = {
        "architecture": architecture,
        "used_pretrained_weights": used_pretrained,
        "dataset_source": data_bundle["dataset_source"],
        "train_samples": split_counts["train"],
        "val_samples": split_counts["val"],
        "test_samples": split_counts["test"],
        "num_epochs": num_epochs,
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
        "total_parameters": param_stats["total_parameters"],
        "trainable_parameters": param_stats["trainable_parameters"],
    }

    save_checkpoint(
        model=model,
        weights_path=MODEL_WEIGHTS_PATH,
        metadata=metadata,
        metadata_path=MODEL_METADATA_PATH,
    )

    eval_results = run_full_evaluation(
        model=model,
        test_loader=data_bundle["test_loader"],
        test_samples=data_bundle["test_samples"],
        history=history,
        device=device,
        metadata=metadata,
        outputs_dir=OUTPUTS_DIR,
    )

    tm = eval_results["test_metrics"]
    print("[6/6] Untouched Test Set Evaluation:")
    print(
        f"      Accuracy: {tm['accuracy'] * 100:.2f}% | Precision: {tm['precision'] * 100:.2f}% | "
        f"Recall: {tm['recall'] * 100:.2f}% | F1-Score: {tm['f1_score'] * 100:.2f}% | ROC-AUC: {tm['roc_auc']:.4f}"
    )
    print(f"      Saved weights -> {MODEL_WEIGHTS_PATH}")
    print(f"      Saved metadata -> {MODEL_METADATA_PATH}")
    print(f"      Saved evaluation & Grad-CAM charts -> {OUTPUTS_DIR}")
    print("=" * 72)
    return eval_results


if __name__ == "__main__":
    main()
