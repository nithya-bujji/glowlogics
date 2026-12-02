"""Exploratory Data Analysis (EDA) visualizations and summary statistics for PricePulse."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import EDA_PLOTS, EDA_SUMMARY_PATH, NUMERIC_FEATURES, OUTPUTS_DIR, TARGET_COLUMN
from src.data_preprocessing import engineer_features

sns.set_theme(style="whitegrid", context="notebook")


def _plot_price_distribution(df: pd.DataFrame, output_path: Path) -> None:
    """Plot distribution of historical base cost vs. dynamic adjusted cost."""
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(
        df["Historical_Cost_of_Ride"],
        bins=35,
        kde=True,
        stat="density",
        color="#3B82F6",
        alpha=0.45,
        label="Historical Base Cost",
        ax=ax,
    )
    sns.histplot(
        df["Adjusted_Ride_Cost"],
        bins=35,
        kde=True,
        stat="density",
        color="#F97316",
        alpha=0.45,
        label="Dynamic Adjusted Cost",
        ax=ax,
    )

    mean_base = df["Historical_Cost_of_Ride"].mean()
    mean_adj = df["Adjusted_Ride_Cost"].mean()
    ax.axvline(mean_base, color="#1D4ED8", linestyle="--", linewidth=1.8, label=f"Base Mean: {mean_base:.1f}")
    ax.axvline(mean_adj, color="#C2410C", linestyle="--", linewidth=1.8, label=f"Adjusted Mean: {mean_adj:.1f}")

    ax.set_title("Historical Base Cost vs. Dynamic Adjusted Cost Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Ride Cost (Currency Units)")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_demand_supply_surge(df: pd.DataFrame, output_path: Path) -> None:
    """Plot demand-to-supply ratio vs. observed surge multiplier with binned trend."""
    surge_multiplier = df["Adjusted_Ride_Cost"] / np.maximum(df["Historical_Cost_of_Ride"], 1e-6)
    ratio = df["demand_supply_ratio"]

    plot_df = pd.DataFrame({"demand_supply_ratio": ratio, "surge_multiplier": surge_multiplier})
    # Clip extreme x-outliers purely for visual readability while keeping full range stats in JSON
    q99 = float(plot_df["demand_supply_ratio"].quantile(0.99))
    visible_df = plot_df[plot_df["demand_supply_ratio"] <= q99].copy()

    fig, ax = plt.subplots(figsize=(9, 5))
    sample_df = visible_df.sample(n=min(2000, len(visible_df)), random_state=42)
    ax.scatter(
        sample_df["demand_supply_ratio"],
        sample_df["surge_multiplier"],
        alpha=0.28,
        s=18,
        color="#2563EB",
        label="Sampled Bookings",
    )

    # Binned average trend line
    visible_df["ratio_bin"] = pd.qcut(visible_df["demand_supply_ratio"], q=12, duplicates="drop")
    trend = (
        visible_df.groupby("ratio_bin", observed=True)
        .agg(x=("demand_supply_ratio", "mean"), y=("surge_multiplier", "mean"))
        .sort_values("x")
    )
    ax.plot(
        trend["x"],
        trend["y"],
        color="#DC2626",
        linewidth=2.5,
        marker="o",
        markersize=5,
        label="Binned Average Surge Trend",
    )
    ax.axhline(1.0, color="#4B5563", linestyle="--", linewidth=1.2, label="1.0x Baseline Rate")

    ax.set_title("Demand-to-Supply Ratio vs. Price Surge Multiplier", fontsize=13, fontweight="bold")
    ax.set_xlabel("Demand-to-Supply Ratio (Riders / Drivers)")
    ax.set_ylabel("Surge Multiplier (Adjusted / Historical Cost)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_time_location_pricing(df: pd.DataFrame, output_path: Path) -> None:
    """Plot average dynamic price grouped by Time of Booking and Location Category."""
    time_order = ["Morning", "Afternoon", "Evening", "Night"]
    loc_order = ["Urban", "Suburban", "Rural"]

    grouped = (
        df.groupby(["Time_of_Booking", "Location_Category"], as_index=False)["Adjusted_Ride_Cost"]
        .mean()
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=grouped,
        x="Time_of_Booking",
        y="Adjusted_Ride_Cost",
        hue="Location_Category",
        order=[t for t in time_order if t in grouped["Time_of_Booking"].unique()],
        hue_order=[l for l in loc_order if l in grouped["Location_Category"].unique()],
        palette=["#1D4ED8", "#0EA5E9", "#10B981"],
        ax=ax,
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=2, fontsize=8)

    ax.set_title("Average Dynamic Price by Time of Booking & Location Category", fontsize=13, fontweight="bold")
    ax.set_xlabel("Time of Booking")
    ax.set_ylabel("Average Dynamic Adjusted Cost")
    ax.legend(title="Location Category")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_correlation_heatmap(df: pd.DataFrame, output_path: Path) -> None:
    """Plot correlation matrix of numerical features and target variable."""
    corr_cols = NUMERIC_FEATURES + [TARGET_COLUMN]
    corr_matrix = df[corr_cols].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        linewidths=0.5,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Numerical Features & Target Price", fontsize=13, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_eda(
    df: pd.DataFrame,
    inspection_report: dict[str, Any],
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, Any]:
    """Run full EDA, save charts and summary JSON, and return summary dictionary."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    enriched = engineer_features(df)

    plot_paths = {
        "price_distribution": outputs_dir / EDA_PLOTS["price_distribution"].name,
        "demand_supply_surge": outputs_dir / EDA_PLOTS["demand_supply_surge"].name,
        "time_location_pricing": outputs_dir / EDA_PLOTS["time_location_pricing"].name,
        "correlation_heatmap": outputs_dir / EDA_PLOTS["correlation_heatmap"].name,
    }

    _plot_price_distribution(enriched, plot_paths["price_distribution"])
    _plot_demand_supply_surge(enriched, plot_paths["demand_supply_surge"])
    _plot_time_location_pricing(enriched, plot_paths["time_location_pricing"])
    _plot_correlation_heatmap(enriched, plot_paths["correlation_heatmap"])

    surge_mult = enriched["Adjusted_Ride_Cost"] / np.maximum(enriched["Historical_Cost_of_Ride"], 1e-6)

    avg_by_time = {
        str(k): round(float(v), 2)
        for k, v in enriched.groupby("Time_of_Booking")["Adjusted_Ride_Cost"].mean().items()
    }
    avg_by_location = {
        str(k): round(float(v), 2)
        for k, v in enriched.groupby("Location_Category")["Adjusted_Ride_Cost"].mean().items()
    }
    avg_by_vehicle = {
        str(k): round(float(v), 2)
        for k, v in enriched.groupby("Vehicle_Type")["Adjusted_Ride_Cost"].mean().items()
    }
    avg_by_loyalty = {
        str(k): round(float(v), 2)
        for k, v in enriched.groupby("Customer_Loyalty_Status")["Adjusted_Ride_Cost"].mean().items()
    }

    numeric_stats = {}
    for col in NUMERIC_FEATURES + [TARGET_COLUMN]:
        series = enriched[col]
        numeric_stats[col] = {
            "mean": round(float(series.mean()), 3),
            "median": round(float(series.median()), 3),
            "std": round(float(series.std()), 3),
            "min": round(float(series.min()), 3),
            "max": round(float(series.max()), 3),
        }

    summary: dict[str, Any] = {
        "inspection": inspection_report,
        "pricing_overview": {
            "avg_historical_cost": round(float(enriched["Historical_Cost_of_Ride"].mean()), 2),
            "avg_adjusted_cost": round(float(enriched["Adjusted_Ride_Cost"].mean()), 2),
            "avg_surge_multiplier": round(float(surge_mult.mean()), 3),
            "median_surge_multiplier": round(float(surge_mult.median()), 3),
            "avg_demand_supply_ratio": round(float(enriched["demand_supply_ratio"].mean()), 3),
            "pct_surge_rides": round(float((surge_mult > 1.05).mean() * 100.0), 2),
            "pct_discount_rides": round(float((surge_mult < 0.95).mean() * 100.0), 2),
        },
        "group_averages": {
            "by_time_of_booking": avg_by_time,
            "by_location_category": avg_by_location,
            "by_vehicle_type": avg_by_vehicle,
            "by_loyalty_status": avg_by_loyalty,
        },
        "numeric_summary": numeric_stats,
        "chart_explanations": {
            "price_distribution": (
                "Compares baseline Historical Cost against Dynamic Adjusted Cost. "
                "The rightward shift in the adjusted distribution shows how demand surges "
                "and peak-period adjustments raise fares above standard base rates."
            ),
            "demand_supply_surge": (
                "Visualizes how the Demand-to-Supply Ratio (Riders divided by Drivers) drives "
                "the surge multiplier. When rider demand exceeds driver supply (> 1.0), the binned "
                "trend line climbs steadily, while oversupplied periods stay near or below 1.0x."
            ),
            "time_location_pricing": (
                "Shows average dynamic prices across booking windows and geographic areas. "
                "Urban rides and peak Evening/Morning commuting hours command higher dynamic fares "
                "than Afternoon or Rural trips."
            ),
            "correlation_heatmap": (
                "Displays linear correlations among numeric features and Adjusted Ride Cost. "
                "Historical Cost, Expected Ride Duration, and Demand-to-Supply Ratio exhibit strong "
                "positive relationships with the final dynamic price."
            ),
        },
    }

    summary_path = outputs_dir / EDA_SUMMARY_PATH.name
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
