"""Data loading, benchmark dataset generation, cleaning, feature engineering, and preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_DATASET_COLUMNS,
    ALLOWED_CATEGORIES,
    BENCHMARK_ROW_COUNT,
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    INPUT_BOUNDS,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RAW_INPUT_COLUMNS,
    TARGET_COLUMN,
    TEST_SIZE,
)


def generate_benchmark_dataset(
    output_path: Path = DATASET_PATH,
    n_rows: int = BENCHMARK_ROW_COUNT,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Deterministically generate a realistic ride-sharing dynamic pricing dataset.

    Args:
        output_path: Where to save the generated CSV file.
        n_rows: Number of booking rows to generate.
        seed: Random seed for full reproducibility.

    Returns:
        The generated pandas DataFrame.
    """
    rng = np.random.default_rng(seed)

    location = rng.choice(
        ["Urban", "Suburban", "Rural"],
        size=n_rows,
        p=[0.48, 0.34, 0.18],
    )
    time_of_booking = rng.choice(
        ["Morning", "Afternoon", "Evening", "Night"],
        size=n_rows,
        p=[0.27, 0.23, 0.32, 0.18],
    )
    loyalty = rng.choice(
        ["Regular", "Silver", "Gold"],
        size=n_rows,
        p=[0.46, 0.32, 0.22],
    )
    vehicle = rng.choice(
        ["Economy", "Premium"],
        size=n_rows,
        p=[0.65, 0.35],
    )

    # Rider demand depends partly on location and booking time
    loc_rider_base = np.select(
        [location == "Urban", location == "Suburban", location == "Rural"],
        [68, 48, 28],
    )
    time_rider_shift = np.select(
        [
            time_of_booking == "Morning",
            time_of_booking == "Afternoon",
            time_of_booking == "Evening",
            time_of_booking == "Night",
        ],
        [14, -4, 22, -6],
    )
    n_riders = np.clip(
        np.round(loc_rider_base + time_rider_shift + rng.normal(0, 16, size=n_rows)),
        10,
        130,
    ).astype(int)

    # Driver supply varies inversely during peak pressure and differs by location
    loc_driver_base = np.select(
        [location == "Urban", location == "Suburban", location == "Rural"],
        [46, 38, 24],
    )
    time_driver_shift = np.select(
        [
            time_of_booking == "Morning",
            time_of_booking == "Afternoon",
            time_of_booking == "Evening",
            time_of_booking == "Night",
        ],
        [-2, 6, -6, -8],
    )
    n_drivers = np.clip(
        np.round(loc_driver_base + time_driver_shift + rng.normal(0, 14, size=n_rows)),
        5,
        100,
    ).astype(int)

    # Customer history & ratings
    past_rides_lambda = np.select(
        [loyalty == "Gold", loyalty == "Silver", loyalty == "Regular"],
        [55, 28, 10],
    )
    n_past_rides = np.clip(
        rng.poisson(lam=past_rides_lambda) + rng.integers(0, 12, size=n_rows),
        0,
        150,
    ).astype(int)

    rating_center = np.select(
        [loyalty == "Gold", loyalty == "Silver", loyalty == "Regular"],
        [4.65, 4.45, 4.25],
    )
    avg_ratings = np.round(
        np.clip(rating_center + rng.normal(0, 0.25, size=n_rows), 3.20, 5.00),
        2,
    )

    # Trip duration (minutes)
    dur_loc_offset = np.select(
        [location == "Urban", location == "Suburban", location == "Rural"],
        [0, 8, 18],
    )
    expected_duration = np.clip(
        np.round(rng.gamma(shape=3.2, scale=14.0, size=n_rows) + dur_loc_offset),
        10,
        180,
    ).astype(int)

    # Historical base cost of ride
    base_flag_fall = np.where(vehicle == "Premium", 75.0, 40.0)
    per_min_rate = np.where(vehicle == "Premium", 9.5, 5.8)
    loc_cost_factor = np.select(
        [location == "Urban", location == "Suburban", location == "Rural"],
        [1.08, 1.00, 0.94],
    )
    historical_cost = np.round(
        np.maximum(
            50.0,
            (base_flag_fall + per_min_rate * expected_duration)
            * loc_cost_factor
            * rng.normal(1.0, 0.04, size=n_rows),
        ),
        2,
    )

    # Nonlinear dynamic surge multiplier driven by supply/demand and context
    demand_supply_ratio = n_riders / np.maximum(n_drivers, 1)
    # Piecewise/smooth surge curve: discount when supply exceeds demand, steeper surge above 1.2x
    demand_multiplier = (
        1.0
        + 0.24 * np.tanh((demand_supply_ratio - 1.15) * 1.15)
        + 0.14 * np.maximum(demand_supply_ratio - 1.5, 0.0) ** 0.85
    )

    time_effect = np.select(
        [
            time_of_booking == "Morning",
            time_of_booking == "Afternoon",
            time_of_booking == "Evening",
            time_of_booking == "Night",
        ],
        [0.06, -0.05, 0.11, 0.04],
    )
    loc_effect = np.select(
        [location == "Urban", location == "Suburban", location == "Rural"],
        [0.05, 0.0, -0.03],
    )
    loyalty_discount = np.select(
        [loyalty == "Gold", loyalty == "Silver", loyalty == "Regular"],
        [-0.06, -0.03, 0.0],
    )
    vehicle_surge_sensitivity = np.where(vehicle == "Premium", 0.04, 0.0)
    rating_effect = np.where(avg_ratings >= 4.7, -0.015, 0.0)

    total_multiplier = np.clip(
        demand_multiplier
        + time_effect
        + loc_effect
        + loyalty_discount
        + vehicle_surge_sensitivity
        + rating_effect
        + rng.normal(0.0, 0.03, size=n_rows),
        0.75,
        2.35,
    )

    adjusted_cost = np.round(np.maximum(45.0, historical_cost * total_multiplier), 2)

    df = pd.DataFrame(
        {
            "Number_of_Riders": n_riders,
            "Number_of_Drivers": n_drivers,
            "Location_Category": location,
            "Customer_Loyalty_Status": loyalty,
            "Number_of_Past_Rides": n_past_rides,
            "Average_Ratings": avg_ratings,
            "Time_of_Booking": time_of_booking,
            "Vehicle_Type": vehicle,
            "Expected_Ride_Duration": expected_duration,
            "Historical_Cost_of_Ride": historical_cost,
            "Adjusted_Ride_Cost": adjusted_cost,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def load_dataset(
    dataset_path: Path = DATASET_PATH,
    generate_if_missing: bool = True,
) -> pd.DataFrame:
    """Load the dynamic pricing dataset from disk, generating benchmark data if absent."""
    if not dataset_path.exists():
        if not generate_if_missing:
            raise FileNotFoundError(
                f"Dataset not found at {dataset_path}. Run train_model.py or place dynamic_pricing.csv in data/."
            )
        generate_benchmark_dataset(output_path=dataset_path)

    df = pd.read_csv(dataset_path)
    missing_cols = [col for col in ALL_DATASET_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset at {dataset_path} is missing required columns: {missing_cols}"
        )
    return df


def inspect_and_clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inspect schema, missing values, and duplicates, and return cleaned DataFrame + report."""
    raw_rows = int(len(df))
    missing_by_col = {col: int(count) for col, count in df.isna().sum().items()}
    total_missing = int(sum(missing_by_col.values()))
    duplicate_rows = int(df.duplicated().sum())

    cleaned = df.copy()
    # Drop rows with missing target variable since supervised regression requires ground truth
    missing_target_rows = int(cleaned[TARGET_COLUMN].isna().sum())
    if missing_target_rows > 0:
        cleaned = cleaned.dropna(subset=[TARGET_COLUMN])

    if duplicate_rows > 0:
        cleaned = cleaned.drop_duplicates()

    cleaned = cleaned.reset_index(drop=True)

    inspection_report = {
        "raw_row_count": raw_rows,
        "cleaned_row_count": int(len(cleaned)),
        "column_count": int(cleaned.shape[1]),
        "columns": list(cleaned.columns),
        "dtypes": {col: str(dtype) for col, dtype in cleaned.dtypes.items()},
        "missing_values_by_column": missing_by_col,
        "total_missing_values": total_missing,
        "missing_target_rows_dropped": missing_target_rows,
        "duplicate_rows_found": duplicate_rows,
        "duplicate_rows_removed": duplicate_rows,
    }
    return cleaned, inspection_report


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-engineered pricing features consistently for training and inference.

    Engineered features:
    - demand_supply_ratio: Number_of_Riders / max(Number_of_Drivers, 1)
    - cost_per_minute: Historical_Cost_of_Ride / max(Expected_Ride_Duration, 1)
    """
    enriched = df.copy()
    riders = pd.to_numeric(enriched["Number_of_Riders"], errors="coerce")
    drivers = pd.to_numeric(enriched["Number_of_Drivers"], errors="coerce")
    hist_cost = pd.to_numeric(enriched["Historical_Cost_of_Ride"], errors="coerce")
    duration = pd.to_numeric(enriched["Expected_Ride_Duration"], errors="coerce")

    enriched["demand_supply_ratio"] = riders / np.maximum(drivers, 1)
    enriched["cost_per_minute"] = hist_cost / np.maximum(duration, 1)
    return enriched


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate engineered feature matrix X and target vector y."""
    enriched = engineer_features(df)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = enriched[feature_cols].copy()
    y = enriched[TARGET_COLUMN].astype(float).copy()
    return X, y


def create_train_test_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform reproducible 80/20 train-test split before fitting any transformers."""
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor() -> ColumnTransformer:
    """Build leakage-free ColumnTransformer (fitted only inside Pipeline on training data)."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def validate_booking_input(booking: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a single booking input dictionary for inference."""
    missing = [col for col in RAW_INPUT_COLUMNS if col not in booking]
    if missing:
        raise ValueError(f"Missing required booking fields: {missing}")

    validated: dict[str, Any] = {}

    for col, (low, high) in INPUT_BOUNDS.items():
        try:
            val = float(booking[col])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{col} must be a valid number.") from exc

        if not np.isfinite(val):
            raise ValueError(f"{col} must be finite.")
        if val < low or val > high:
            raise ValueError(f"{col} must be between {low} and {high} (got {val}).")

        if col in {"Number_of_Riders", "Number_of_Drivers", "Number_of_Past_Rides"}:
            validated[col] = int(round(val))
        else:
            validated[col] = round(val, 2)

    for col, allowed in ALLOWED_CATEGORIES.items():
        val = str(booking[col]).strip()
        if val not in allowed:
            raise ValueError(f"{col} must be one of {allowed} (got {val!r}).")
        validated[col] = val

    return validated
