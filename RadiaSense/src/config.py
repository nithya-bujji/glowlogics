"""Central configuration, paths, hyperparameters, and clinical constants for RadiaSense."""

from __future__ import annotations

from pathlib import Path

# Project directories anchored safely via Path(__file__).resolve()
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic_scans"
CUSTOM_DATA_DIR = DATA_DIR / "custom_dataset"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Image & preprocessing configuration
IMAGE_SIZE: tuple[int, int] = (224, 224)
IMAGE_CHANNELS = 3
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Standardized binary diagnostic classes (0 = Normal, 1 = Abnormal)
CLASS_NAMES: list[str] = ["Normal", "Abnormal / Pathology Detected"]
FOLDER_CLASS_NAMES: list[str] = ["Normal", "Abnormal"]
CLASS_TO_IDX: dict[str, int] = {
    "Normal": 0,
    "Abnormal": 1,
}

# Supported imaging modalities
MODALITIES: list[str] = ["Chest X-Ray", "Brain MRI"]

MODALITY_CONFIG: dict[str, dict[str, str]] = {
    "Chest X-Ray": {
        "short_code": "CXR",
        "anatomy": "Thoracic Radiograph (PA/AP View)",
        "normal_summary": (
            "Lungs appear clear and symmetrically aerated without focal consolidation, "
            "pleural effusion, or discrete pulmonary mass. Cardiothoracic silhouette and "
            "mediastinal contours are within expected baseline limits."
        ),
        "abnormal_prefix": (
            "Focal radiographic opacity / pulmonary infiltrate detected in the"
        ),
        "kaggle_reference": "Kaggle Chest X-Ray Images (Pneumonia) — paultimothymooney/chest-xray-pneumonia",
    },
    "Brain MRI": {
        "short_code": "MRI",
        "anatomy": "Axial Cranial MRI (T1-Contrast / FLAIR Prototype)",
        "normal_summary": (
            "Symmetric cerebral hemispheres with preserved gray-white differentiation, "
            "intact midline structures, and unremarkable ventricular configuration. "
            "No discrete hyperintense mass lesion or abnormal parenchymal focus identified."
        ),
        "abnormal_prefix": (
            "Localized hyperintense parenchymal lesion / mass effect detected in the"
        ),
        "kaggle_reference": "Kaggle Brain Tumor MRI Dataset — masoudnickparvar/brain-tumor-mri-dataset",
    },
}

# Reproducibility, dataset generation, and split ratios
RANDOM_STATE = 42
SYNTHETIC_SAMPLES_PER_GROUP = 80  # 80 * 2 modalities * 2 classes = 320 total scans
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Model & training hyperparameters
DEFAULT_ARCHITECTURE = "resnet18"
SUPPORTED_ARCHITECTURES: list[str] = ["resnet18", "resnet50"]
BATCH_SIZE = 16
NUM_EPOCHS = 10
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0  # Safe default across Windows and Streamlit environments

# Risk stratification thresholds on P(Abnormal)
RISK_THRESHOLDS = {
    "low_max": 0.30,
    "moderate_max": 0.65,
}

# Saved model artifact paths
MODEL_WEIGHTS_PATH = MODELS_DIR / "radiasense_resnet18.pth"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Saved EDA & evaluation output paths
EDA_SUMMARY_PATH = OUTPUTS_DIR / "eda_summary.json"
EVALUATION_RESULTS_PATH = OUTPUTS_DIR / "evaluation_results.json"

CLASS_DISTRIBUTION_PLOT = OUTPUTS_DIR / "class_distribution.png"
SAMPLE_SCANS_GRID_PLOT = OUTPUTS_DIR / "sample_scans_grid.png"
TRAINING_CURVES_PLOT = OUTPUTS_DIR / "training_curves.png"
CONFUSION_MATRIX_PLOT = OUTPUTS_DIR / "confusion_matrix.png"
ROC_CURVE_PLOT = OUTPUTS_DIR / "roc_curve.png"
GRADCAM_GRID_PLOT = OUTPUTS_DIR / "gradcam_comparison_grid.png"


def ensure_directories() -> None:
    """Create required RadiaSense directories if they do not exist."""
    for directory in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
