"""Central configuration, paths, schema, and constants for PricePulse."""

from pathlib import Path

# Project directories anchored safely via Path(__file__).resolve()
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

DATASET_PATH = DATA_DIR / "dynamic_pricing.csv"

# Saved model artifact paths
RIDGE_MODEL_PATH = MODELS_DIR / "ridge_model.joblib"
RF_MODEL_PATH = MODELS_DIR / "random_forest.joblib"
GB_MODEL_PATH = MODELS_DIR / "gradient_boosting.joblib"
FINAL_MODEL_PATH = MODELS_DIR / "final_pricing_model.joblib"

MODEL_ARTIFACTS = {
    "Ridge Regression": RIDGE_MODEL_PATH,
    "Random Forest Regressor": RF_MODEL_PATH,
    "Gradient Boosting Regressor": GB_MODEL_PATH,
}

# Saved output report & plot paths
EDA_SUMMARY_PATH = OUTPUTS_DIR / "eda_summary.json"
EVALUATION_RESULTS_PATH = OUTPUTS_DIR / "evaluation_results.json"

EDA_PLOTS = {
    "price_distribution": OUTPUTS_DIR / "price_distribution.png",
    "demand_supply_surge": OUTPUTS_DIR / "demand_supply_surge.png",
    "time_location_pricing": OUTPUTS_DIR / "time_location_pricing.png",
    "correlation_heatmap": OUTPUTS_DIR / "correlation_heatmap.png",
}

EVAL_PLOTS = {
    "actual_vs_predicted": OUTPUTS_DIR / "actual_vs_predicted.png",
    "feature_importance": OUTPUTS_DIR / "feature_importance.png",
}

# Reproducibility and split configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2
BENCHMARK_ROW_COUNT = 8000

# Dataset schema
TARGET_COLUMN = "Adjusted_Ride_Cost"

RAW_NUMERIC_FEATURES = [
    "Number_of_Riders",
    "Number_of_Drivers",
    "Number_of_Past_Rides",
    "Average_Ratings",
    "Expected_Ride_Duration",
    "Historical_Cost_of_Ride",
]

ENGINEERED_NUMERIC_FEATURES = [
    "demand_supply_ratio",
    "cost_per_minute",
]

NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES

CATEGORICAL_FEATURES = [
    "Location_Category",
    "Customer_Loyalty_Status",
    "Time_of_Booking",
    "Vehicle_Type",
]

RAW_INPUT_COLUMNS = [
    "Number_of_Riders",
    "Number_of_Drivers",
    "Location_Category",
    "Customer_Loyalty_Status",
    "Number_of_Past_Rides",
    "Average_Ratings",
    "Time_of_Booking",
    "Vehicle_Type",
    "Expected_Ride_Duration",
    "Historical_Cost_of_Ride",
]
ALL_DATASET_COLUMNS = RAW_INPUT_COLUMNS + [TARGET_COLUMN]

ALLOWED_CATEGORIES = {
    "Location_Category": ["Urban", "Suburban", "Rural"],
    "Customer_Loyalty_Status": ["Regular", "Silver", "Gold"],
    "Time_of_Booking": ["Morning", "Afternoon", "Evening", "Night"],
    "Vehicle_Type": ["Economy", "Premium"],
}

# Reasonable validation bounds for booking simulation inputs
INPUT_BOUNDS = {
    "Number_of_Riders": (1, 500),
    "Number_of_Drivers": (1, 500),
    "Number_of_Past_Rides": (0, 2000),
    "Average_Ratings": (1.0, 5.0),
    "Expected_Ride_Duration": (1.0, 600.0),
    "Historical_Cost_of_Ride": (1.0, 10000.0),
}
