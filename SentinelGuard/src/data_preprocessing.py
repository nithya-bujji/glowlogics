"""Dataset loading, inspection, cleaning, and leakage-free splitting utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATASET_PATH,
    EXPECTED_COLUMNS,
    FEATURE_NAMES,
    INSPECTION_REPORT_PATH,
    KAGGLE_DATASET_URL,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def load_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the Kaggle Credit Card Fraud Detection CSV and verify its schema."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            f"Please download 'creditcard.csv' from:\n"
            f"  {KAGGLE_DATASET_URL}\n"
            f"and place it inside '{path.parent}'."
        )

    df = pd.read_csv(path)
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {missing_cols}. "
            f"Expected columns: {EXPECTED_COLUMNS}"
        )

    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect dataset shape, dtypes, missing values, duplicates, and class balance."""
    missing_by_col = {col: int(count) for col, count in df.isnull().sum().items()}
    total_missing = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    class_counts_raw = df[TARGET_COLUMN].value_counts(dropna=True).to_dict()
    legit_count = int(class_counts_raw.get(0, 0))
    fraud_count = int(class_counts_raw.get(1, 0))
    total_rows = int(len(df))

    fraud_pct = (fraud_count / total_rows * 100.0) if total_rows > 0 else 0.0
    legit_pct = (legit_count / total_rows * 100.0) if total_rows > 0 else 0.0
    imbalance_ratio = (legit_count / fraud_count) if fraud_count > 0 else None

    return {
        "rows": total_rows,
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "total_missing_values": total_missing,
        "missing_values_by_column": missing_by_col,
        "duplicate_rows": duplicate_rows,
        "class_distribution": {
            "legitimate_count": legit_count,
            "fraudulent_count": fraud_count,
            "legitimate_percentage": round(legit_pct, 4),
            "fraudulent_percentage": round(fraud_pct, 4),
            "imbalance_ratio_legit_to_fraud": (
                round(imbalance_ratio, 2) if imbalance_ratio is not None else None
            ),
        },
        "amount_summary": {
            "min": float(df["Amount"].min()),
            "median": float(df["Amount"].median()),
            "mean": float(df["Amount"].mean()),
            "max": float(df["Amount"].max()),
        },
    }


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean target nulls and exact duplicates prior to train-test splitting.

    Removing exact duplicate rows before splitting prevents identical transactions
    from appearing in both training and testing sets (data leakage).
    """
    initial_rows = int(len(df))

    # Drop rows with missing target labels if any exist
    cleaned = df.dropna(subset=[TARGET_COLUMN]).copy()
    missing_target_dropped = initial_rows - int(len(cleaned))

    # Validate target labels are binary (0 or 1)
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)
    invalid_targets = ~cleaned[TARGET_COLUMN].isin([0, 1])
    if invalid_targets.any():
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' must contain only 0 and 1."
        )

    # Remove exact duplicate rows so they cannot leak across train/test splits
    before_dedup = int(len(cleaned))
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - int(len(cleaned))

    # Keep columns in deterministic canonical order
    cleaned = cleaned[EXPECTED_COLUMNS]

    cleaning_summary = {
        "initial_rows": initial_rows,
        "missing_target_dropped": missing_target_dropped,
        "duplicates_removed": duplicates_removed,
        "final_rows": int(len(cleaned)),
    }
    return cleaned, cleaning_summary


def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate exact ordered feature matrix X and target vector y."""
    X = df[FEATURE_NAMES].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform reproducible stratified train-test split preserving fraud ratio."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def compute_training_statistics(
    X_train: pd.DataFrame, y_train: pd.Series
) -> dict[str, Any]:
    """Compute feature statistics exclusively on training data (no data leakage).

    Used for UI default input values and explainable risk deviation baselines.
    """
    overall_stats: dict[str, dict[str, float]] = {}
    legit_mask = y_train == 0
    fraud_mask = y_train == 1

    legit_df = X_train.loc[legit_mask]
    fraud_df = X_train.loc[fraud_mask]

    legit_baseline: dict[str, dict[str, float]] = {}
    fraud_baseline: dict[str, dict[str, float]] = {}

    for col in FEATURE_NAMES:
        series = X_train[col].dropna()
        overall_stats[col] = {
            "median": float(series.median()),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=0)) or 1.0,
            "min": float(series.min()),
            "max": float(series.max()),
        }

        legit_series = legit_df[col].dropna()
        legit_std = float(legit_series.std(ddof=0))
        legit_baseline[col] = {
            "mean": float(legit_series.mean()),
            "median": float(legit_series.median()),
            "std": legit_std if legit_std > 1e-9 else 1.0,
        }

        if len(fraud_df) > 0:
            fraud_series = fraud_df[col].dropna()
            fraud_std = float(fraud_series.std(ddof=0))
            fraud_baseline[col] = {
                "mean": float(fraud_series.mean()),
                "median": float(fraud_series.median()),
                "std": fraud_std if fraud_std > 1e-9 else 1.0,
            }

    return {
        "overall": overall_stats,
        "legitimate_baseline": legit_baseline,
        "fraud_baseline": fraud_baseline,
    }


def validate_transaction_input(
    transaction_values: dict[str, Any],
) -> tuple[bool, list[str], pd.DataFrame | None]:
    """Validate user-supplied transaction features and return an ordered DataFrame."""
    errors: list[str] = []
    parsed_row: dict[str, float] = {}

    for feature in FEATURE_NAMES:
        if feature not in transaction_values:
            errors.append(f"Missing required feature: '{feature}'.")
            continue

        raw_val = transaction_values[feature]
        try:
            numeric_val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"Feature '{feature}' must be a valid number.")
            continue

        if not np.isfinite(numeric_val):
            errors.append(f"Feature '{feature}' must be a finite number (not NaN/Inf).")
            continue

        if feature == "Time" and numeric_val < 0:
            errors.append("Feature 'Time' cannot be negative.")
        if feature == "Amount" and numeric_val < 0:
            errors.append("Feature 'Amount' cannot be negative.")

        parsed_row[feature] = numeric_val

    if errors:
        return False, errors, None

    # Construct single-row DataFrame in the exact feature order expected by models
    ordered_df = pd.DataFrame([parsed_row], columns=FEATURE_NAMES)
    return True, [], ordered_df


def save_inspection_report(
    raw_inspection: dict[str, Any],
    cleaning_summary: dict[str, int],
    split_summary: dict[str, int],
    output_path: Path = INSPECTION_REPORT_PATH,
) -> None:
    """Save dataset inspection, cleaning, and split metadata as JSON."""
    payload = {
        "raw_dataset": raw_inspection,
        "cleaning": cleaning_summary,
        "split": split_summary,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
