"""Dataset generation, Kaggle ImageFolder loading, transforms, EDA, and DataLoaders for RadiaSense."""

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
from PIL import Image, ImageFilter
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.config import (
    BATCH_SIZE,
    CLASS_DISTRIBUTION_PLOT,
    CLASS_NAMES,
    CUSTOM_DATA_DIR,
    EDA_SUMMARY_PATH,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODALITIES,
    NUM_WORKERS,
    OUTPUTS_DIR,
    RANDOM_STATE,
    SAMPLE_SCANS_GRID_PLOT,
    SYNTHETIC_DATA_DIR,
    SYNTHETIC_SAMPLES_PER_GROUP,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

# Common folder names encountered in Kaggle Chest X-Ray & Brain Tumor MRI datasets
NORMAL_FOLDER_ALIASES = {"normal", "notumor", "no_tumor", "no", "healthy", "negative", "0"}
ABNORMAL_FOLDER_ALIASES = {
    "abnormal",
    "pneumonia",
    "tumor",
    "glioma",
    "meningioma",
    "pituitary",
    "yes",
    "positive",
    "pathology",
    "1",
}
VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def get_transforms(train: bool = True) -> transforms.Compose:
    """Return preprocessing and optional augmentation transforms for 224x224 scans."""
    if train:
        return transforms.Compose(
            [
                transforms.Resize(IMAGE_SIZE),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=8),
                transforms.ColorJitter(brightness=0.10, contrast=0.10),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def preprocess_pil_image(image: Image.Image) -> torch.Tensor:
    """Convert a PIL image to a normalized (1, 3, 224, 224) batch tensor for inference."""
    rgb_image = image.convert("RGB")
    tensor = get_transforms(train=False)(rgb_image)
    return tensor.unsqueeze(0)


def _generate_chest_xray_array(
    is_abnormal: bool,
    rng: np.random.Generator,
    size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Synthesize a realistic thoracic radiograph array (H, W) in [0, 1]."""
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - w / 2.0) / (w / 2.0)  # [-1, 1]
    yn = (yy - h / 2.0) / (h / 2.0)  # [-1, 1]

    # Subtle anatomical jitter
    dx = float(rng.uniform(-0.04, 0.04))
    dy = float(rng.uniform(-0.04, 0.04))
    scale = float(rng.uniform(0.93, 1.07))
    x = (xn - dx) / scale
    y = (yn - dy) / scale

    # Soft thoracic soft-tissue base
    canvas = np.full((h, w), 0.14, dtype=np.float32)
    torso_mask = np.exp(-((x / 0.88) ** 4 + ((y - 0.05) / 0.95) ** 4))
    canvas += 0.34 * torso_mask

    # Bilateral lung fields (radiolucent darker cavities)
    left_lung = ((x + 0.34) / 0.28) ** 2 + ((y + 0.04) / 0.56) ** 2
    right_lung = ((x - 0.34) / 0.28) ** 2 + ((y + 0.04) / 0.56) ** 2
    lung_mask = np.clip(
        1.0 / (1.0 + np.exp(np.clip(7.5 * (left_lung - 1.0), -40.0, 40.0)))
        + 1.0 / (1.0 + np.exp(np.clip(7.5 * (right_lung - 1.0), -40.0, 40.0))),
        0.0,
        1.0,
    )
    canvas -= 0.26 * lung_mask

    # Central spine / mediastinum column
    spine = np.exp(-((x / 0.12) ** 2)) * np.exp(-((y / 0.92) ** 4))
    vertebrae = 0.05 * np.sin(y * 26.0) * spine
    canvas += 0.30 * spine + vertebrae

    # Cardiac silhouette slightly towards anatomical left (right side of PA image)
    heart = np.exp(-(((x - 0.14) / 0.22) ** 2 + ((y - 0.24) / 0.22) ** 2))
    canvas += 0.22 * heart

    # Subtle curved rib cage striations across thoracic cavity
    rib_arcs = 0.045 * np.sin((y - 0.18 * (x**2)) * 28.0) * torso_mask
    canvas += rib_arcs

    # Vascular hilar markings radiating from center
    hilum_dist = np.sqrt((x * 1.1) ** 2 + (y + 0.05) ** 2)
    vascular = 0.035 * np.exp(-hilum_dist * 3.0) * lung_mask * (0.5 + 0.5 * np.cos(np.arctan2(y, x) * 10.0))
    canvas += vascular

    # Hemidiaphragm bright lower border
    diaphragm = np.exp(-(((y - 0.55 + 0.10 * np.cos(x * 3.2)) / 0.09) ** 2)) * torso_mask
    canvas += 0.18 * diaphragm

    # Localized focal pulmonary opacity / consolidation for Abnormal scans
    if is_abnormal:
        side = -1.0 if rng.random() < 0.5 else 1.0
        cx = side * float(rng.uniform(0.24, 0.44))
        cy = float(rng.uniform(-0.28, 0.24))
        rx = float(rng.uniform(0.11, 0.17))
        ry = float(rng.uniform(0.11, 0.18))
        intensity = float(rng.uniform(0.36, 0.48))

        primary_lesion = np.exp(-(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2))
        # Secondary adjacent lobule for irregular infiltrate appearance
        ox = cx + float(rng.uniform(-0.07, 0.07))
        oy = cy + float(rng.uniform(-0.07, 0.07))
        secondary_lesion = 0.55 * np.exp(-(((x - ox) / (rx * 0.7)) ** 2 + ((y - oy) / (ry * 0.7)) ** 2))
        canvas += intensity * np.clip(primary_lesion + secondary_lesion, 0.0, 1.15)

    # Radiographic noise and contrast calibration
    noise = rng.normal(0.0, 0.022, size=(h, w)).astype(np.float32)
    contrast = float(rng.uniform(0.92, 1.08))
    brightness = float(rng.uniform(-0.04, 0.04))
    canvas = (canvas - 0.5) * contrast + 0.5 + brightness + noise
    return np.clip(canvas, 0.0, 1.0)


def _generate_brain_mri_array(
    is_abnormal: bool,
    rng: np.random.Generator,
    size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Synthesize a realistic axial cranial MRI slice array (H, W) in [0, 1]."""
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - w / 2.0) / (w / 2.0)
    yn = (yy - h / 2.0) / (h / 2.0)

    dx = float(rng.uniform(-0.04, 0.04))
    dy = float(rng.uniform(-0.04, 0.04))
    scale = float(rng.uniform(0.92, 1.06))
    x = (xn - dx) / scale
    y = (yn - dy) / scale

    # Cranial ellipse radius
    r = np.sqrt((x / 0.66) ** 2 + (y / 0.80) ** 2)

    # Dark MRI background
    canvas = np.full((h, w), 0.03, dtype=np.float32)

    # Bright cortical bone / scalp ring
    skull_ring = np.exp(-(((r - 0.94) / 0.055) ** 2))
    canvas += 0.74 * skull_ring

    # Brain parenchyma interior mask
    brain_mask = 1.0 / (1.0 + np.exp(np.clip(16.0 * (r - 0.86), -40.0, 40.0)))
    phase1 = float(rng.uniform(0, 2 * np.pi))
    phase2 = float(rng.uniform(0, 2 * np.pi))
    gyri = 0.065 * np.sin(x * 18.0 + phase1) * np.cos(y * 16.0 + phase2)
    gyri += 0.040 * np.sin((x + y) * 24.0 + phase1)
    parenchyma = (0.36 + gyri) * brain_mask
    canvas += parenchyma

    # Central longitudinal fissure
    fissure = np.exp(-((x / 0.018) ** 2)) * brain_mask
    canvas -= 0.14 * fissure

    # Symmetric dark butterfly-shaped lateral ventricles
    vent_l = np.exp(-(((x + 0.09) / 0.065) ** 2 + ((y + 0.03 - 0.35 * (x + 0.09)) / 0.16) ** 2))
    vent_r = np.exp(-(((x - 0.09) / 0.065) ** 2 + ((y + 0.03 + 0.35 * (x - 0.09)) / 0.16) ** 2))
    ventricles = np.clip(vent_l + vent_r, 0.0, 1.0) * brain_mask
    canvas -= 0.25 * ventricles

    # Localized hyperintense intracranial tumor mass + peritumoral edema for Abnormal scans
    if is_abnormal:
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        rad = float(rng.uniform(0.18, 0.42))
        tx = rad * 0.66 * np.cos(angle)
        ty = rad * 0.80 * np.sin(angle)
        tr = float(rng.uniform(0.10, 0.15))

        dist_t = np.sqrt((x - tx) ** 2 + (y - ty) ** 2)
        edema = 0.22 * np.exp(-((dist_t / (tr * 1.45)) ** 2)) * brain_mask
        core = 0.48 * np.exp(-((dist_t / tr) ** 2)) * brain_mask
        # Subtle ring-enhancing rim
        ring = 0.16 * np.exp(-(((dist_t - tr * 0.72) / (tr * 0.25)) ** 2)) * brain_mask
        canvas += edema + core + ring

    noise = rng.normal(0.0, 0.018, size=(h, w)).astype(np.float32)
    contrast = float(rng.uniform(0.93, 1.07))
    canvas = (canvas - 0.4) * contrast + 0.4 + noise
    return np.clip(canvas, 0.0, 1.0)


def generate_synthetic_scan(
    modality: str,
    is_abnormal: bool,
    rng: np.random.Generator,
    size: tuple[int, int] = IMAGE_SIZE,
) -> Image.Image:
    """Generate a single synthetic medical image (RGB PIL.Image) for Chest X-Ray or Brain MRI."""
    if modality == "Chest X-Ray":
        arr = _generate_chest_xray_array(is_abnormal=is_abnormal, rng=rng, size=size)
    elif modality == "Brain MRI":
        arr = _generate_brain_mri_array(is_abnormal=is_abnormal, rng=rng, size=size)
    else:
        raise ValueError(f"Unsupported modality '{modality}'. Choose from {MODALITIES}.")

    uint8_gray = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(uint8_gray).filter(ImageFilter.GaussianBlur(radius=0.5))
    return img.convert("RGB")


def generate_synthetic_dataset(
    output_dir: Path = SYNTHETIC_DATA_DIR,
    samples_per_group: int = SYNTHETIC_SAMPLES_PER_GROUP,
    seed: int = RANDOM_STATE,
    force: bool = False,
) -> Path:
    """Deterministically generate Chest X-Ray & Brain MRI synthetic dataset in ImageFolder format."""
    normal_dir = output_dir / "Normal"
    abnormal_dir = output_dir / "Abnormal"

    if (
        not force
        and normal_dir.exists()
        and abnormal_dir.exists()
        and any(normal_dir.iterdir())
        and any(abnormal_dir.iterdir())
    ):
        return output_dir

    normal_dir.mkdir(parents=True, exist_ok=True)
    abnormal_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    for modality in MODALITIES:
        mod_slug = "chest_xray" if modality == "Chest X-Ray" else "brain_mri"
        for class_label, is_abnormal in (("Normal", False), ("Abnormal", True)):
            target_dir = output_dir / class_label
            cls_slug = class_label.lower()
            for idx in range(samples_per_group):
                scan_img = generate_synthetic_scan(modality=modality, is_abnormal=is_abnormal, rng=rng)
                file_path = target_dir / f"{mod_slug}_{cls_slug}_{idx:03d}.png"
                scan_img.save(file_path, format="PNG")

    return output_dir


def resolve_dataset_dir() -> tuple[Path, str]:
    """Return active dataset root path and source description (custom Kaggle vs synthetic)."""
    if CUSTOM_DATA_DIR.exists():
        subdirs = [d for d in CUSTOM_DATA_DIR.iterdir() if d.is_dir()]
        has_images = any(
            f.suffix.lower() in VALID_IMAGE_EXTENSIONS
            for sub in subdirs
            for f in sub.iterdir()
            if f.is_file()
        )
        if len(subdirs) >= 2 and has_images:
            return CUSTOM_DATA_DIR, "Custom / Kaggle ImageFolder Dataset"

    dataset_path = generate_synthetic_dataset()
    return dataset_path, "Automated Synthetic Medical Scan Dataset (Chest X-Ray & Brain MRI)"


def infer_modality_from_path(file_path: str | Path) -> str:
    """Infer modality label from filename/path conventions when available."""
    lowered = str(file_path).lower()
    if "brain" in lowered or "mri" in lowered or "glioma" in lowered or "tumor" in lowered:
        return "Brain MRI"
    if "chest" in lowered or "xray" in lowered or "x-ray" in lowered or "pneumonia" in lowered or "cxr" in lowered:
        return "Chest X-Ray"
    return "Chest X-Ray"


def infer_modality_from_image(image: Image.Image) -> str:
    """Heuristic modality detector comparing peripheral darkness & central symmetry."""
    gray = np.asarray(image.convert("L").resize((112, 112)), dtype=np.float32) / 255.0
    # Brain MRI typically has a very dark outer background border around the skull
    border_pixels = np.concatenate([gray[:8, :].ravel(), gray[-8:, :].ravel(), gray[:, :8].ravel(), gray[:, -8:].ravel()])
    center_col = float(gray[25:85, 50:62].mean())
    left_lung_zone = float(gray[35:75, 22:42].mean())
    right_lung_zone = float(gray[35:75, 70:90].mean())

    # Chest X-ray has a bright mediastinal column relative to darker flanking lung fields
    if border_pixels.mean() < 0.08 and (center_col - 0.5 * (left_lung_zone + right_lung_zone)) < 0.10:
        return "Brain MRI"
    return "Chest X-Ray"


def _map_folder_name_to_binary_label(folder_name: str) -> int:
    """Map standard ImageFolder class names deterministically to 0 (Normal) or 1 (Abnormal)."""
    clean = folder_name.strip().lower()
    if clean in NORMAL_FOLDER_ALIASES:
        return 0
    if clean in ABNORMAL_FOLDER_ALIASES:
        return 1
    # Fallback: treat anything containing 'normal' or 'no' as 0, else 1
    if "normal" in clean or "notumor" in clean:
        return 0
    return 1


class MedicalScanSubset(Dataset):
    """PyTorch Dataset wrapping selected file paths, binary labels, and transforms."""

    def __init__(
        self,
        samples: list[tuple[str, int, str]],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path_str, label, _modality = self.samples[index]
        with Image.open(path_str) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb)
        else:
            tensor = transforms.ToTensor()(rgb)
        return tensor, label


def load_imagefolder_records(dataset_dir: Path) -> list[dict[str, Any]]:
    """Scan an ImageFolder directory and return normalized binary records with modality tags."""
    folder_ds = datasets.ImageFolder(root=str(dataset_dir))
    idx_to_folder = {idx: name for name, idx in folder_ds.class_to_idx.items()}

    records: list[dict[str, Any]] = []
    for path_str, raw_idx in folder_ds.samples:
        folder_name = idx_to_folder[raw_idx]
        binary_label = _map_folder_name_to_binary_label(folder_name)
        modality = infer_modality_from_path(path_str)
        records.append(
            {
                "path": path_str,
                "label": binary_label,
                "class_name": CLASS_NAMES[binary_label],
                "folder_name": folder_name,
                "modality": modality,
            }
        )
    return records


def run_dataset_eda(
    records: list[dict[str, Any]],
    dataset_source: str,
    split_counts: dict[str, int],
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, Any]:
    """Generate EDA class distribution chart, sample scan grid, and JSON summary."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    normal_count = sum(1 for r in records if r["label"] == 0)
    abnormal_count = sum(1 for r in records if r["label"] == 1)

    modality_counts: dict[str, dict[str, int]] = {}
    for mod in MODALITIES:
        modality_counts[mod] = {
            "Normal": sum(1 for r in records if r["modality"] == mod and r["label"] == 0),
            "Abnormal": sum(1 for r in records if r["modality"] == mod and r["label"] == 1),
        }

    # 1. Class & Modality Distribution Plot
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].bar(
        ["Normal (0)", "Abnormal (1)"],
        [normal_count, abnormal_count],
        color=["#0D9488", "#DC2626"],
        width=0.52,
        edgecolor="#1E293B",
    )
    axes[0].set_title("Overall Class Distribution", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Number of Scans")
    for idx, val in enumerate([normal_count, abnormal_count]):
        axes[0].text(idx, val + max(1, len(records) * 0.015), f"{val}", ha="center", fontweight="bold")
    axes[0].set_ylim(0, max(normal_count, abnormal_count) * 1.18 + 1)

    x_pos = np.arange(len(MODALITIES))
    bar_w = 0.34
    mod_normal = [modality_counts[m]["Normal"] for m in MODALITIES]
    mod_abn = [modality_counts[m]["Abnormal"] for m in MODALITIES]
    axes[1].bar(x_pos - bar_w / 2, mod_normal, width=bar_w, label="Normal", color="#0D9488", edgecolor="#1E293B")
    axes[1].bar(x_pos + bar_w / 2, mod_abn, width=bar_w, label="Abnormal", color="#DC2626", edgecolor="#1E293B")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(MODALITIES)
    axes[1].set_title("Scan Distribution by Modality & Class", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Number of Scans")
    axes[1].legend()
    axes[1].set_ylim(0, max(mod_normal + mod_abn + [1]) * 1.22 + 1)

    fig.tight_layout()
    fig.savefig(outputs_dir / CLASS_DISTRIBUTION_PLOT.name, dpi=150)
    plt.close(fig)

    # 2. Sample Scans Grid (2x2 or up to 4 representative examples)
    fig_grid, axes_grid = plt.subplots(2, 2, figsize=(8.2, 8.2))
    sample_specs = [
        ("Chest X-Ray", 0, "Chest X-Ray — Normal"),
        ("Chest X-Ray", 1, "Chest X-Ray — Abnormal (Opacity)"),
        ("Brain MRI", 0, "Brain MRI — Normal"),
        ("Brain MRI", 1, "Brain MRI — Abnormal (Lesion)"),
    ]
    for ax, (mod, lbl, title) in zip(axes_grid.ravel(), sample_specs):
        match = next((r for r in records if r["modality"] == mod and r["label"] == lbl), None)
        if match is None:
            match = next((r for r in records if r["label"] == lbl), records[0])
        with Image.open(match["path"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.axis("off")

    fig_grid.suptitle("Representative Diagnostic Imaging Samples (224×224)", fontsize=13, fontweight="bold")
    fig_grid.tight_layout()
    fig_grid.savefig(outputs_dir / SAMPLE_SCANS_GRID_PLOT.name, dpi=150)
    plt.close(fig_grid)

    eda_summary = {
        "dataset_source": dataset_source,
        "total_images": len(records),
        "image_size": list(IMAGE_SIZE),
        "class_counts": {
            "Normal": normal_count,
            "Abnormal": abnormal_count,
        },
        "modality_breakdown": modality_counts,
        "splits": split_counts,
    }
    with (outputs_dir / EDA_SUMMARY_PATH.name).open("w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    return eda_summary


def create_dataloaders(
    dataset_dir: Path | None = None,
    batch_size: int = BATCH_SIZE,
    random_state: int = RANDOM_STATE,
    num_workers: int = NUM_WORKERS,
) -> dict[str, Any]:
    """Build stratified Train / Validation / Test PyTorch DataLoaders from ImageFolder."""
    if dataset_dir is None:
        dataset_dir, dataset_source = resolve_dataset_dir()
    else:
        dataset_source = f"Dataset Directory ({dataset_dir.name})"

    records = load_imagefolder_records(dataset_dir)
    if len(records) < 10:
        raise ValueError(f"Expected at least 10 images in {dataset_dir}, found {len(records)}.")

    strat_keys = [f"{r['modality']}::{r['label']}" for r in records]
    # Fallback to label-only stratification if any subgroup has < 3 samples
    unique_counts = {k: strat_keys.count(k) for k in set(strat_keys)}
    if any(c < 3 for c in unique_counts.values()):
        strat_keys = [str(r["label"]) for r in records]

    indices = np.arange(len(records))
    val_test_ratio = VAL_RATIO + TEST_RATIO
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=val_test_ratio,
        random_state=random_state,
        stratify=strat_keys,
    )

    temp_strat = [strat_keys[i] for i in temp_idx]
    if any(temp_strat.count(k) < 2 for k in set(temp_strat)):
        temp_strat = [str(records[i]["label"]) for i in temp_idx]

    relative_test_ratio = TEST_RATIO / val_test_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_ratio,
        random_state=random_state,
        stratify=temp_strat,
    )

    def _to_tuples(idxs: np.ndarray) -> list[tuple[str, int, str]]:
        return [(records[i]["path"], records[i]["label"], records[i]["modality"]) for i in idxs]

    train_samples = _to_tuples(train_idx)
    val_samples = _to_tuples(val_idx)
    test_samples = _to_tuples(test_idx)

    train_ds = MedicalScanSubset(train_samples, transform=get_transforms(train=True))
    val_ds = MedicalScanSubset(val_samples, transform=get_transforms(train=False))
    test_ds = MedicalScanSubset(test_samples, transform=get_transforms(train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    split_counts = {
        "train": len(train_samples),
        "val": len(val_samples),
        "test": len(test_samples),
        "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
    }

    return {
        "dataset_dir": dataset_dir,
        "dataset_source": dataset_source,
        "records": records,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "train_samples": train_samples,
        "val_samples": val_samples,
        "test_samples": test_samples,
        "split_counts": split_counts,
    }
