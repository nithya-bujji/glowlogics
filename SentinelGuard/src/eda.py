"""Exploratory Data Analysis (EDA) visualization and summary generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import EDA_SUMMARY_PATH, OUTPUTS_DIR, TARGET_COLUMN

sns.set_theme(style="whitegrid", context="notebook")


def _save_figure(fig: plt.Figure, output_path: Path) -> None:
    """Save figure cleanly and release memory."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(df: pd.DataFrame, outputs_dir: Path) -> dict[str, Any]:
    """Plot legitimate vs fraudulent transaction counts (linear & log scales)."""
    counts = df[TARGET_COLUMN].value_counts().reindex([0, 1], fill_value=0)
    legit_count = int(counts[0])
    fraud_count = int(counts[1])
    total = legit_count + fraud_count
    fraud_pct = (fraud_count / total * 100.0) if total > 0 else 0.0
    legit_pct = (legit_count / total * 100.0) if total > 0 else 0.0

    labels = ["Legitimate (0)", "Fraudulent (1)"]
    values = [legit_count, fraud_count]
    colors = ["#2E86AB", "#D9534F"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: Linear scale
    bars_lin = axes[0].bar(labels, values, color=colors, edgecolor="black", alpha=0.9)
    axes[0].set_title("Transaction Class Counts (Linear Scale)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Number of Transactions")
    for bar, val, pct in zip(bars_lin, values, [legit_pct, fraud_pct]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:,}\n({pct:.3f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(values) * 1.18 if max(values) > 0 else 1)

    # Right: Log scale so minority fraud class is clearly visible
    safe_values = [max(v, 1) for v in values]
    bars_log = axes[1].bar(labels, safe_values, color=colors, edgecolor="black", alpha=0.9)
    axes[1].set_yscale("log")
    axes[1].set_title("Transaction Class Counts (Log Scale)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Number of Transactions (log10)")
    for bar, val in zip(bars_log, values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            max(val, 1) * 1.15,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[1].set_ylim(0.8, max(safe_values) * 4.0)

    fig.suptitle(
        "Severe Class Imbalance: Legitimate vs Fraudulent Transactions",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    filename = "class_distribution.png"
    _save_figure(fig, outputs_dir / filename)

    return {
        "filename": filename,
        "title": "Legitimate vs Fraudulent Transaction Counts",
        "explanation": (
            f"Shows extreme class imbalance: {legit_count:,} legitimate transactions "
            f"({legit_pct:.3f}%) versus {fraud_count:,} fraudulent transactions "
            f"({fraud_pct:.3f}%). Because fraud is so rare, accuracy alone is misleading "
            "and class-weighted learning plus Precision/Recall/F1/ROC-AUC are essential."
        ),
    }


def plot_amount_distribution(df: pd.DataFrame, outputs_dir: Path) -> dict[str, Any]:
    """Plot overall transaction amount distribution and log-amount class comparison."""
    p99 = float(np.percentile(df["Amount"], 99)) if len(df) > 0 else 1.0
    clipped_amount = df["Amount"].clip(upper=max(p99, 1.0))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Overall amount histogram (clipped at 99th percentile for readability)
    axes[0].hist(
        clipped_amount,
        bins=45,
        color="#3B7A57",
        edgecolor="white",
        alpha=0.85,
    )
    axes[0].set_title(
        f"Overall Transaction Amount (Clipped at 99th Pct: ${p99:,.2f})",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("Transaction Amount")
    axes[0].set_ylabel("Frequency")

    # Right: Log1p amount density comparing legitimate vs fraudulent
    legit_log = np.log1p(df.loc[df[TARGET_COLUMN] == 0, "Amount"])
    fraud_log = np.log1p(df.loc[df[TARGET_COLUMN] == 1, "Amount"])

    if len(legit_log) > 0:
        axes[1].hist(
            legit_log,
            bins=40,
            density=True,
            alpha=0.55,
            color="#2E86AB",
            label="Legitimate (0)",
        )
    if len(fraud_log) > 0:
        axes[1].hist(
            fraud_log,
            bins=40,
            density=True,
            alpha=0.60,
            color="#D9534F",
            label="Fraudulent (1)",
        )
    axes[1].set_title(
        "Log-Transformed Amount Density: Legitimate vs Fraud",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].set_xlabel("log(1 + Amount)")
    axes[1].set_ylabel("Density")
    axes[1].legend()

    fig.suptitle("Transaction Amount Distribution", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    filename = "amount_distribution.png"
    _save_figure(fig, outputs_dir / filename)

    return {
        "filename": filename,
        "title": "Transaction Amount Distribution",
        "explanation": (
            "Most transactions are small amounts (right-skewed distribution). "
            "Comparing log(1 + Amount) densities highlights how fraudulent transactions "
            "often concentrate in distinct value ranges compared to everyday legitimate purchases."
        ),
    }


def plot_fraud_amount_distribution(df: pd.DataFrame, outputs_dir: Path) -> dict[str, Any]:
    """Plot transaction amount distribution specifically for fraudulent transactions."""
    fraud_amounts = df.loc[df[TARGET_COLUMN] == 1, "Amount"]
    mean_val = float(fraud_amounts.mean()) if len(fraud_amounts) > 0 else 0.0
    median_val = float(fraud_amounts.median()) if len(fraud_amounts) > 0 else 0.0
    max_val = float(fraud_amounts.max()) if len(fraud_amounts) > 0 else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].hist(
        fraud_amounts,
        bins=35,
        color="#D9534F",
        edgecolor="white",
        alpha=0.85,
    )
    axes[0].axvline(
        mean_val, color="#1F2937", linestyle="--", linewidth=1.8, label=f"Mean: ${mean_val:,.2f}"
    )
    axes[0].axvline(
        median_val, color="#F59E0B", linestyle="-.", linewidth=1.8, label=f"Median: ${median_val:,.2f}"
    )
    axes[0].set_title("Fraudulent Transaction Amounts Histogram", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Transaction Amount")
    axes[0].set_ylabel("Fraud Count")
    axes[0].legend()

    sns.boxplot(x=fraud_amounts, ax=axes[1], color="#E07A5F")
    axes[1].set_title("Fraudulent Transaction Amounts Spread", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Transaction Amount")

    fig.suptitle(
        f"Fraudulent Transaction Amount Analysis (Max: ${max_val:,.2f})",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    filename = "fraud_amount_distribution.png"
    _save_figure(fig, outputs_dir / filename)

    return {
        "filename": filename,
        "title": "Fraudulent Transaction Amount Distribution",
        "explanation": (
            f"Examines only fraudulent transactions: the median fraud amount is ${median_val:,.2f} "
            f"and the mean is ${mean_val:,.2f} (max ${max_val:,.2f}). "
            "This shows fraudsters frequently test cards with low-to-moderate amounts rather than only huge purchases."
        ),
    }


def plot_correlation_heatmap(df: pd.DataFrame, outputs_dir: Path) -> dict[str, Any]:
    """Plot full correlation matrix heatmap across dataset features and Class."""
    corr_matrix = df.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(15, 12))
    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        linewidths=0.3,
        linecolor="#F0F0F0",
        square=True,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        ax=ax,
    )
    ax.set_title(
        "Feature Correlation Heatmap (Time, V1-V28, Amount, and Class)",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    fig.tight_layout()

    filename = "correlation_heatmap.png"
    _save_figure(fig, outputs_dir / filename)

    return {
        "filename": filename,
        "title": "Feature Correlation Heatmap",
        "explanation": (
            "Visualizes linear correlations across all features. Because V1-V28 come from "
            "Principal Component Analysis (PCA), they are nearly uncorrelated with one another, "
            "while several specific components show noticeable positive or negative correlation with Class."
        ),
    }


def plot_top_class_correlations(df: pd.DataFrame, outputs_dir: Path) -> dict[str, Any]:
    """Plot the top 15 features most strongly correlated with the fraud label Class."""
    corr_with_class = df.corr(numeric_only=True)[TARGET_COLUMN].drop(TARGET_COLUMN)
    top_features = corr_with_class.reindex(
        corr_with_class.abs().sort_values(ascending=False).head(15).index
    ).sort_values()

    colors = ["#D9534F" if val > 0 else "#2E86AB" for val in top_features.values]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(top_features.index, top_features.values, color=colors, edgecolor="black", alpha=0.9)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_title("Top 15 Features Correlated with Fraud (Class)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Pearson Correlation with Class")
    ax.set_ylabel("Feature")

    for bar, val in zip(bars, top_features.values):
        offset = 0.005 if val >= 0 else -0.005
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.5,
        )

    xlim = max(abs(top_features.values).max() * 1.18, 0.1)
    ax.set_xlim(-xlim, xlim)
    fig.tight_layout()

    filename = "top_class_correlations.png"
    _save_figure(fig, outputs_dir / filename)

    strongest_pos = top_features.idxmax()
    strongest_neg = top_features.idxmin()

    return {
        "filename": filename,
        "title": "Top Features Correlated with Fraud",
        "explanation": (
            f"Ranks the 15 features with the strongest linear relationship to fraud. "
            f"Red bars indicate positive correlation (e.g., {strongest_pos}: {top_features[strongest_pos]:+.3f}) "
            f"and blue bars indicate negative correlation (e.g., {strongest_neg}: {top_features[strongest_neg]:+.3f})."
        ),
    }


def plot_time_distribution(df: pd.DataFrame, outputs_dir: Path) -> dict[str, Any]:
    """Plot transaction time distribution (in hours) for legitimate vs fraudulent transactions."""
    legit_hours = df.loc[df[TARGET_COLUMN] == 0, "Time"] / 3600.0
    fraud_hours = df.loc[df[TARGET_COLUMN] == 1, "Time"] / 3600.0

    fig, ax = plt.subplots(figsize=(11, 4.8))
    if len(legit_hours) > 0:
        ax.hist(
            legit_hours,
            bins=48,
            density=True,
            alpha=0.50,
            color="#2E86AB",
            label="Legitimate (0)",
        )
    if len(fraud_hours) > 0:
        ax.hist(
            fraud_hours,
            bins=48,
            density=True,
            alpha=0.60,
            color="#D9534F",
            label="Fraudulent (1)",
        )
    ax.set_title("Transaction Time Distribution (Elapsed Hours)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Elapsed Time (Hours from First Transaction)")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()

    filename = "time_distribution.png"
    _save_figure(fig, outputs_dir / filename)

    return {
        "filename": filename,
        "title": "Transaction Time Distribution",
        "explanation": (
            "Compares when legitimate and fraudulent transactions occur over the observation window. "
            "Legitimate transactions follow clear daily cycles (dips during night hours), "
            "whereas fraudulent transactions are often more evenly spread or spike during off-peak hours."
        ),
    }


def run_eda(
    df: pd.DataFrame,
    outputs_dir: Path = OUTPUTS_DIR,
    summary_path: Path = EDA_SUMMARY_PATH,
) -> list[dict[str, Any]]:
    """Generate all EDA plots and save a JSON metadata summary."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    visualizations = [
        plot_class_distribution(df, outputs_dir),
        plot_amount_distribution(df, outputs_dir),
        plot_fraud_amount_distribution(df, outputs_dir),
        plot_correlation_heatmap(df, outputs_dir),
        plot_top_class_correlations(df, outputs_dir),
        plot_time_distribution(df, outputs_dir),
    ]

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"visualizations": visualizations}, f, indent=2)

    return visualizations
