"""Unit and integration tests for the PricePulse dynamic pricing pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import ALL_DATASET_COLUMNS, RANDOM_STATE
from src.data_preprocessing import (
    build_preprocessor,
    create_train_test_split,
    engineer_features,
    generate_benchmark_dataset,
    inspect_and_clean_data,
    validate_booking_input,
)
from src.eda import run_eda
from src.modeling import train_and_evaluate
from src.pricing_engine import (
    classify_pricing_tier,
    predict_dynamic_price,
    simulate_price_elasticity,
)


def test_benchmark_dataset_generation_is_deterministic(tmp_path: Path) -> None:
    """Generating the benchmark dataset twice with seed=42 produces identical data under 1 MB."""
    path_a = tmp_path / "a.csv"
    path_b = tmp_path / "b.csv"

    df_a = generate_benchmark_dataset(output_path=path_a, n_rows=500, seed=RANDOM_STATE)
    df_b = generate_benchmark_dataset(output_path=path_b, n_rows=500, seed=RANDOM_STATE)

    assert list(df_a.columns) == ALL_DATASET_COLUMNS
    assert len(df_a) == 500
    assert df_a.equals(df_b)
    assert path_a.stat().st_size < 1_000_000


def test_clean_duplicates_and_missing_target(tmp_path: Path) -> None:
    """inspect_and_clean_data removes duplicates and NaN targets accurately."""
    csv_path = tmp_path / "sample.csv"
    df = generate_benchmark_dataset(output_path=csv_path, n_rows=50, seed=42)

    dup_row = df.iloc[[0]].copy()
    nan_target_row = df.iloc[[1]].copy()
    nan_target_row["Adjusted_Ride_Cost"] = np.nan

    dirty_df = pd.concat([df, dup_row, nan_target_row], ignore_index=True)
    cleaned_df, report = inspect_and_clean_data(dirty_df)

    assert report["raw_row_count"] == 52
    assert report["duplicate_rows_removed"] >= 1
    assert report["missing_target_rows_dropped"] == 1
    assert cleaned_df["Adjusted_Ride_Cost"].isna().sum() == 0
    assert len(cleaned_df) == 50


def test_feature_engineering_computes_ratios_safely() -> None:
    """engineer_features computes demand_supply_ratio and cost_per_minute with zero guards."""
    sample = pd.DataFrame(
        [
            {
                "Number_of_Riders": 60,
                "Number_of_Drivers": 20,
                "Location_Category": "Urban",
                "Customer_Loyalty_Status": "Gold",
                "Number_of_Past_Rides": 30,
                "Average_Ratings": 4.7,
                "Time_of_Booking": "Evening",
                "Vehicle_Type": "Premium",
                "Expected_Ride_Duration": 30,
                "Historical_Cost_of_Ride": 300.0,
            },
            {
                "Number_of_Riders": 15,
                "Number_of_Drivers": 0,
                "Location_Category": "Rural",
                "Customer_Loyalty_Status": "Regular",
                "Number_of_Past_Rides": 2,
                "Average_Ratings": 4.1,
                "Time_of_Booking": "Afternoon",
                "Vehicle_Type": "Economy",
                "Expected_Ride_Duration": 0,
                "Historical_Cost_of_Ride": 100.0,
            },
        ]
    )

    enriched = engineer_features(sample)
    assert enriched.loc[0, "demand_supply_ratio"] == pytest.approx(3.0)
    assert enriched.loc[0, "cost_per_minute"] == pytest.approx(10.0)
    # Zero drivers / zero duration safely clamped to 1
    assert enriched.loc[1, "demand_supply_ratio"] == pytest.approx(15.0)
    assert enriched.loc[1, "cost_per_minute"] == pytest.approx(100.0)


def test_leakage_free_split_and_end_to_end_training(tmp_path: Path) -> None:
    """Full EDA, 80/20 split, training, evaluation, saving, and inference work end-to-end."""
    data_path = tmp_path / "dynamic_pricing.csv"
    models_dir = tmp_path / "models"
    outputs_dir = tmp_path / "outputs"

    df = generate_benchmark_dataset(output_path=data_path, n_rows=600, seed=RANDOM_STATE)
    clean_df, report = inspect_and_clean_data(df)

    eda_summary = run_eda(clean_df, inspection_report=report, outputs_dir=outputs_dir)
    assert (outputs_dir / "price_distribution.png").exists()
    assert (outputs_dir / "demand_supply_surge.png").exists()
    assert (outputs_dir / "time_location_pricing.png").exists()
    assert (outputs_dir / "correlation_heatmap.png").exists()
    assert (outputs_dir / "eda_summary.json").exists()
    assert eda_summary["inspection"]["cleaned_row_count"] == 600

    # Preprocessor starts unfitted
    pre = build_preprocessor()
    assert not hasattr(pre, "transformers_")

    X_train, X_test, y_train, y_test = create_train_test_split(clean_df)
    assert len(X_train) == 480
    assert len(X_test) == 120

    eval_results = train_and_evaluate(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        models_dir=models_dir,
        outputs_dir=outputs_dir,
    )

    assert (models_dir / "ridge_model.joblib").exists()
    assert (models_dir / "random_forest.joblib").exists()
    assert (models_dir / "gradient_boosting.joblib").exists()
    assert (models_dir / "final_pricing_model.joblib").exists()
    assert (outputs_dir / "actual_vs_predicted.png").exists()
    assert (outputs_dir / "feature_importance.png").exists()
    assert (outputs_dir / "evaluation_results.json").exists()

    with (outputs_dir / "evaluation_results.json").open("r", encoding="utf-8") as f:
        saved_eval = json.load(f)

    # Best model must match highest test R² score
    expected_best = max(
        saved_eval["models"].keys(),
        key=lambda m: saved_eval["models"][m]["r2_score"],
    )
    assert eval_results["best_model_name"] == expected_best

    # Inference with saved model
    loaded_model = joblib.load(models_dir / "final_pricing_model.joblib")
    booking = {
        "Number_of_Riders": 80,
        "Number_of_Drivers": 30,
        "Location_Category": "Urban",
        "Customer_Loyalty_Status": "Gold",
        "Number_of_Past_Rides": 40,
        "Average_Ratings": 4.8,
        "Time_of_Booking": "Evening",
        "Vehicle_Type": "Premium",
        "Expected_Ride_Duration": 35.0,
        "Historical_Cost_of_Ride": 420.0,
    }
    prediction = predict_dynamic_price(booking, model=loaded_model)

    assert prediction["recommended_price"] > 0
    assert prediction["multiplier"] == pytest.approx(
        round(prediction["recommended_price"] / prediction["base_cost"], 2),
        abs=0.02,
    )
    assert 0.05 <= prediction["conversion_probability"] <= 0.98
    assert prediction["expected_revenue"] == pytest.approx(
        round(prediction["recommended_price"] * prediction["conversion_probability"], 2),
        abs=0.05,
    )
    assert len(prediction["rationale_drivers"]) >= 4

    elasticity_df = simulate_price_elasticity(booking)
    assert len(elasticity_df) == 25
    assert elasticity_df["multiplier"].min() == pytest.approx(0.80)
    assert elasticity_df["multiplier"].max() == pytest.approx(2.00)
    assert elasticity_df["conversion_probability"].is_monotonic_decreasing


def test_pricing_tier_classification_and_input_validation() -> None:
    """Pricing tiers and input validation handle edge cases cleanly."""
    assert classify_pricing_tier(0.88) == "Discount / Off-Peak"
    assert classify_pricing_tier(1.02) == "Standard Rate"
    assert classify_pricing_tier(1.22) == "Moderate Surge"
    assert classify_pricing_tier(1.50) == "High Demand Surge"

    valid_booking = {
        "Number_of_Riders": 50,
        "Number_of_Drivers": 40,
        "Location_Category": "Suburban",
        "Customer_Loyalty_Status": "Silver",
        "Number_of_Past_Rides": 15,
        "Average_Ratings": 4.4,
        "Time_of_Booking": "Morning",
        "Vehicle_Type": "Economy",
        "Expected_Ride_Duration": 25,
        "Historical_Cost_of_Ride": 200.0,
    }
    normalized = validate_booking_input(valid_booking)
    assert normalized["Number_of_Riders"] == 50

    bad_category = dict(valid_booking, Location_Category="SpaceStation")
    with pytest.raises(ValueError, match="Location_Category"):
        validate_booking_input(bad_category)

    bad_drivers = dict(valid_booking, Number_of_Drivers=0)
    with pytest.raises(ValueError, match="Number_of_Drivers"):
        validate_booking_input(bad_drivers)
