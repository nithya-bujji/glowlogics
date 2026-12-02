"""Inference engine, conversion probability estimation, rationale generation, and elasticity simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import CATEGORICAL_FEATURES, FINAL_MODEL_PATH, NUMERIC_FEATURES
from src.data_preprocessing import engineer_features, validate_booking_input


def load_final_model(model_path: Path = FINAL_MODEL_PATH) -> Pipeline:
    """Load the persisted best pricing model pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. Run `python train_model.py` first."
        )
    return joblib.load(model_path)


def classify_pricing_tier(multiplier: float) -> str:
    """Classify the surge/discount multiplier into a human-readable pricing tier."""
    if multiplier < 0.95:
        return "Discount / Off-Peak"
    if multiplier <= 1.10:
        return "Standard Rate"
    if multiplier <= 1.35:
        return "Moderate Surge"
    return "High Demand Surge"


def estimate_conversion_probability(multiplier: float, booking: dict[str, Any]) -> float:
    """Estimate booking conversion probability using a price-elasticity logistic curve."""
    loyalty_bonus = {
        "Regular": 0.0,
        "Silver": 0.18,
        "Gold": 0.38,
    }.get(booking["Customer_Loyalty_Status"], 0.0)

    vehicle_bonus = 0.12 if booking["Vehicle_Type"] == "Premium" else 0.0
    rating_bonus = (float(booking["Average_Ratings"]) - 4.2) * 0.25

    # Higher multipliers decrease conversion probability smoothly
    logit = 1.65 - 2.65 * (multiplier - 1.0) + loyalty_bonus + vehicle_bonus + rating_bonus
    prob = 1.0 / (1.0 + np.exp(-logit))
    return round(float(np.clip(prob, 0.05, 0.98)), 4)


def build_pricing_rationale(
    booking: dict[str, Any],
    demand_supply_ratio: float,
    cost_per_minute: float,
    multiplier: float,
) -> list[str]:
    """Generate clear, plain-English pricing rationale drivers for a booking."""
    reasons: list[str] = []

    if demand_supply_ratio >= 1.8:
        reasons.append(
            f"Strong upward pressure: demand-to-supply ratio is high at {demand_supply_ratio:.2f}x "
            f"({booking['Number_of_Riders']} riders vs. {booking['Number_of_Drivers']} drivers)."
        )
    elif demand_supply_ratio >= 1.2:
        reasons.append(
            f"Moderate demand pressure: {booking['Number_of_Riders']} riders competing for "
            f"{booking['Number_of_Drivers']} drivers ({demand_supply_ratio:.2f}x ratio)."
        )
    elif demand_supply_ratio < 0.9:
        reasons.append(
            f"Abundant driver supply: demand-to-supply ratio is low ({demand_supply_ratio:.2f}x), "
            "putting downward/discount pressure on the fare."
        )
    else:
        reasons.append(
            f"Balanced market supply: {booking['Number_of_Riders']} riders and "
            f"{booking['Number_of_Drivers']} drivers ({demand_supply_ratio:.2f}x ratio)."
        )

    time_notes = {
        "Evening": "Evening rush-hour booking typically experiences elevated peak demand.",
        "Morning": "Morning commute window adds moderate upward demand pressure.",
        "Night": "Late-night booking reflects reduced driver availability.",
        "Afternoon": "Afternoon off-peak window helps keep surge multipliers lower.",
    }
    reasons.append(time_notes[booking["Time_of_Booking"]])

    loc_notes = {
        "Urban": "Urban zone carries higher ride density and stronger surge sensitivity.",
        "Suburban": "Suburban zone has balanced demand elasticity.",
        "Rural": "Rural zone generally sees steadier pricing with lower surge sensitivity.",
    }
    reasons.append(loc_notes[booking["Location_Category"]])

    loyalty = booking["Customer_Loyalty_Status"]
    if loyalty == "Gold":
        reasons.append("Gold loyalty status softens surge impact and improves booking retention.")
    elif loyalty == "Silver":
        reasons.append("Silver loyalty status provides modest fare protection and retention lift.")
    else:
        reasons.append("Regular loyalty tier receives standard market pricing without loyalty cushion.")

    reasons.append(
        f"{booking['Vehicle_Type']} trip ({booking['Expected_Ride_Duration']:.0f} min, "
        f"base rate {cost_per_minute:.2f}/min) yields a {multiplier:.2f}x overall multiplier."
    )
    return reasons


def predict_dynamic_price(
    booking: dict[str, Any],
    model: Pipeline | None = None,
) -> dict[str, Any]:
    """Validate booking inputs, engineer features, predict dynamic price, and compute KPIs."""
    validated = validate_booking_input(booking)
    active_model = model if model is not None else load_final_model()

    input_df = pd.DataFrame([validated])
    enriched_df = engineer_features(input_df)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    raw_pred = float(active_model.predict(enriched_df[feature_cols])[0])
    recommended_price = round(max(1.0, raw_pred), 2)

    base_cost = float(validated["Historical_Cost_of_Ride"])
    multiplier = round(recommended_price / max(base_cost, 1e-6), 4)
    pct_change = round((multiplier - 1.0) * 100.0, 2)
    pricing_tier = classify_pricing_tier(multiplier)

    conversion_prob = estimate_conversion_probability(multiplier, validated)
    expected_revenue = round(recommended_price * conversion_prob, 2)

    demand_supply_ratio = round(float(enriched_df["demand_supply_ratio"].iloc[0]), 4)
    cost_per_minute = round(float(enriched_df["cost_per_minute"].iloc[0]), 4)

    rationale = build_pricing_rationale(
        validated,
        demand_supply_ratio=demand_supply_ratio,
        cost_per_minute=cost_per_minute,
        multiplier=multiplier,
    )

    return {
        "recommended_price": recommended_price,
        "base_cost": round(base_cost, 2),
        "multiplier": round(multiplier, 2),
        "pct_change": pct_change,
        "pricing_tier": pricing_tier,
        "conversion_probability": conversion_prob,
        "expected_revenue": expected_revenue,
        "demand_supply_ratio": demand_supply_ratio,
        "cost_per_minute": cost_per_minute,
        "rationale_drivers": rationale,
        "validated_input": validated,
    }


def simulate_price_elasticity(
    booking: dict[str, Any],
    multipliers: np.ndarray | None = None,
) -> pd.DataFrame:
    """Simulate conversion probability and expected revenue across 0.8x to 2.0x multipliers."""
    validated = validate_booking_input(booking)
    base_cost = float(validated["Historical_Cost_of_Ride"])

    if multipliers is None:
        multipliers = np.round(np.linspace(0.80, 2.00, 25), 2)

    rows = []
    for mult in multipliers:
        m = float(mult)
        candidate_price = round(base_cost * m, 2)
        conv_prob = estimate_conversion_probability(m, validated)
        exp_rev = round(candidate_price * conv_prob, 2)
        rows.append(
            {
                "multiplier": m,
                "simulated_price": candidate_price,
                "conversion_probability": conv_prob,
                "expected_revenue": exp_rev,
            }
        )

    return pd.DataFrame(rows)
