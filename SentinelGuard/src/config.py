"""Central configuration constants and file paths for SentinelGuard."""

from pathlib import Path

# Base project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Dataset path (Kaggle Credit Card Fraud Detection dataset)
DATASET_FILENAME = "creditcard.csv"
DATASET_PATH = DATA_DIR / DATASET_FILENAME
KAGGLE_DATASET_URL = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"

# Exact column schema expected from creditcard.csv
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURE_NAMES = ["Time"] + PCA_FEATURES + ["Amount"]
TARGET_COLUMN = "Class"
EXPECTED_COLUMNS = FEATURE_NAMES + [TARGET_COLUMN]

# Reproducibility and splitting settings
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Saved model artifact paths
LOGISTIC_MODEL_PATH = MODELS_DIR / "logistic_regression.joblib"
RF_MODEL_PATH = MODELS_DIR / "random_forest.joblib"
FINAL_MODEL_PATH = MODELS_DIR / "final_model.joblib"

# Saved EDA & evaluation artifact paths
INSPECTION_REPORT_PATH = OUTPUTS_DIR / "dataset_inspection.json"
EDA_SUMMARY_PATH = OUTPUTS_DIR / "eda_summary.json"
EVALUATION_RESULTS_PATH = OUTPUTS_DIR / "evaluation_results.json"
MODEL_COMPARISON_CSV_PATH = OUTPUTS_DIR / "model_comparison.csv"

# Risk score tier thresholds (probability of Class 1)
LOW_RISK_THRESHOLD = 0.30
HIGH_RISK_THRESHOLD = 0.50


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
