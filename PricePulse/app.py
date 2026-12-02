"""Streamlit web dashboard for PricePulse — Dynamic Pricing & Revenue Optimization Engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import ALLOWED_CATEGORIES, INPUT_BOUNDS
from src.pricing_engine import predict_dynamic_price, simulate_price_elasticity

st.set_page_config(page_title="PricePulse — Dynamic Pricing Engine", layout="wide")

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
OUTPUTS_DIR = APP_DIR / "outputs"

FINAL_MODEL_FILE = MODELS_DIR / "final_pricing_model.joblib"
EDA_SUMMARY_FILE = OUTPUTS_DIR / "eda_summary.json"
EVAL_RESULTS_FILE = OUTPUTS_DIR / "evaluation_results.json"


@st.cache_resource
def get_saved_model():
    """Load the persisted final pricing pipeline once without retraining."""
    return joblib.load(FINAL_MODEL_FILE)


@st.cache_data
def load_json_report(file_path_str: str) -> dict[str, Any]:
    """Load a saved JSON report from disk."""
    with Path(file_path_str).open("r", encoding="utf-8") as f:
        return json.load(f)


def check_artifacts_ready() -> bool:
    """Verify that trained models and evaluation outputs exist before rendering pages."""
    required = [FINAL_MODEL_FILE, EDA_SUMMARY_FILE, EVAL_RESULTS_FILE]
    missing = [p for p in required if not p.exists()]
    if missing:
        st.error(
            "Saved model artifacts or evaluation outputs were not found. "
            "Please run `python train_model.py` inside the `PricePulse/` folder first."
        )
        st.code("cd PricePulse\npython train_model.py", language="bash")
        return False
    return True


def render_home_page(eda_summary: dict[str, Any], eval_results: dict[str, Any]) -> None:
    """Render Page 1: Home Dashboard."""
    st.title("PricePulse — Dynamic Pricing & Revenue Optimization Engine")
    st.markdown(
        "A beginner-friendly, end-to-end Machine Learning application that predicts optimal "
        "dynamic ride prices from real-time demand, driver supply, customer loyalty, and trip context."
    )

    st.info(
        "**Prototype Notice:** PricePulse is an educational analytics and pricing simulation prototype, "
        "not a live commercial billing engine."
    )

    best_name = eval_results["best_model_name"]
    best_metrics = eval_results["models"][best_name]
    overview = eda_summary["pricing_overview"]
    inspection = eda_summary["inspection"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Clean Training + Test Rows", f"{inspection['cleaned_row_count']:,}")
    col2.metric("Active Best Model", best_name.replace(" Regressor", ""))
    col3.metric("Test R² Score", f"{best_metrics['r2_score']:.4f}")
    col4.metric("Avg Surge Multiplier", f"{overview['avg_surge_multiplier']:.2f}x")

    st.divider()
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Project Purpose")
        st.markdown(
            """
            Ride-sharing and on-demand service platforms balance fluctuating rider demand against
            limited driver supply. Static pricing either leaves revenue on the table during peak
            rush hours or discourages bookings when supply is plentiful.

            **PricePulse** helps analysts and product teams:
            - Predict an optimal **Adjusted Ride Cost** using supervised regression models.
            - Measure **Surge / Discount Multipliers** relative to baseline historical cost.
            - Estimate **Booking Conversion Probability** and **Expected Revenue**.
            - Understand **why** a price changed through clear, plain-English pricing rationale.
            """
        )

    with right_col:
        st.subheader("Machine Learning Workflow")
        st.markdown(
            """
            1. **Data Inspection & Cleaning:** Load `dynamic_pricing.csv`, check data types and missing values, and remove duplicate rows.
            2. **Domain Feature Engineering:** Compute `demand_supply_ratio` and `cost_per_minute` identically for training and prediction.
            3. **Leakage-Free 80/20 Split:** Split before scaling or encoding so test records stay completely unseen.
            4. **Preprocessing Pipeline:** Standardize numeric features (`StandardScaler`) and encode categories (`OneHotEncoder`) inside Scikit-learn `Pipeline` objects.
            5. **Model Comparison & Selection:** Train **Ridge Regression**, **Random Forest**, and **Gradient Boosting**, then automatically select the top R² performer.
            """
        )

    st.subheader("Dataset & Evaluation Snapshot")
    snap1, snap2, snap3 = st.columns(3)
    snap1.metric("Avg Historical Base Cost", f"{overview['avg_historical_cost']:.2f}")
    snap2.metric("Avg Dynamic Adjusted Cost", f"{overview['avg_adjusted_cost']:.2f}")
    snap3.metric("Test RMSE / MAE", f"{best_metrics['rmse']:.2f} / {best_metrics['mae']:.2f}")


def render_eda_page(eda_summary: dict[str, Any]) -> None:
    """Render Page 2: Exploratory Data Analysis."""
    st.title("Exploratory Data Analysis (EDA)")
    st.markdown(
        "Visual exploration of ride-sharing pricing patterns, supply-demand dynamics, "
        "and feature relationships saved from the training dataset."
    )

    explanations = eda_summary.get("chart_explanations", {})
    overview = eda_summary["pricing_overview"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Surge Rides (>1.05x)", f"{overview['pct_surge_rides']:.1f}%")
    m2.metric("Discount Rides (<0.95x)", f"{overview['pct_discount_rides']:.1f}%")
    m3.metric("Avg Demand/Supply Ratio", f"{overview['avg_demand_supply_ratio']:.2f}")
    m4.metric("Median Multiplier", f"{overview['median_surge_multiplier']:.2f}x")

    st.divider()

    row1_left, row1_right = st.columns(2)
    with row1_left:
        st.subheader("1. Base vs. Dynamic Price Distribution")
        st.image(str(OUTPUTS_DIR / "price_distribution.png"), use_container_width=True)
        st.caption(explanations.get("price_distribution", ""))

    with row1_right:
        st.subheader("2. Demand-to-Supply Ratio vs. Surge")
        st.image(str(OUTPUTS_DIR / "demand_supply_surge.png"), use_container_width=True)
        st.caption(explanations.get("demand_supply_surge", ""))

    row2_left, row2_right = st.columns(2)
    with row2_left:
        st.subheader("3. Time of Booking & Location Pricing")
        st.image(str(OUTPUTS_DIR / "time_location_pricing.png"), use_container_width=True)
        st.caption(explanations.get("time_location_pricing", ""))

    with row2_right:
        st.subheader("4. Numerical Feature Correlations")
        st.image(str(OUTPUTS_DIR / "correlation_heatmap.png"), use_container_width=True)
        st.caption(explanations.get("correlation_heatmap", ""))

    st.subheader("Numeric Feature Summary Statistics")
    stats_df = pd.DataFrame(eda_summary["numeric_summary"]).T
    st.dataframe(stats_df, use_container_width=True)


def render_model_performance_page(eval_results: dict[str, Any]) -> None:
    """Render Page 3: Model Performance & Comparison."""
    st.title("Model Performance & Evaluation")
    st.markdown(
        f"All three regression pipelines were trained on the same **{eval_results['train_samples']:,}** "
        f"training rows and evaluated on the same untouched **{eval_results['test_samples']:,}** test rows "
        f"(`random_state={eval_results['random_state']}`)."
    )

    st.success(f"**Selected Final Model:** {eval_results['best_model_name']} — {eval_results['selection_reason']}")

    rows = []
    for model_name, metrics in eval_results["models"].items():
        rows.append(
            {
                "Model": model_name,
                "R² Score": metrics["r2_score"],
                "RMSE": metrics["rmse"],
                "MAE": metrics["mae"],
                "Selected": "Yes" if model_name == eval_results["best_model_name"] else "No",
            }
        )
    comparison_df = pd.DataFrame(rows).sort_values("R² Score", ascending=False).reset_index(drop=True)

    st.subheader("Model Comparison Table")
    st.dataframe(
        comparison_df.style.format({"R² Score": "{:.4f}", "RMSE": "{:.2f}", "MAE": "{:.2f}"}),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Why R², RMSE, and MAE Together?")
    metric_notes = eval_results.get("metrics_explanation", {})
    c1, c2, c3 = st.columns(3)
    c1.info(f"**R² Score**\n\n{metric_notes.get('r2_score', '')}")
    c2.info(f"**RMSE**\n\n{metric_notes.get('rmse', '')}")
    c3.info(f"**MAE**\n\n{metric_notes.get('mae', '')}")

    st.divider()
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Actual vs. Predicted Ride Prices")
        st.image(str(OUTPUTS_DIR / "actual_vs_predicted.png"), use_container_width=True)
        st.caption(
            "Points closer to the red dashed diagonal (y = x) indicate more accurate predictions "
            "across low, medium, and high-surge fares."
        )

    with col_right:
        st.subheader("Top Feature Importances")
        st.image(str(OUTPUTS_DIR / "feature_importance.png"), use_container_width=True)
        st.caption(
            "Shows which input and engineered features contributed most to the selected model's pricing decisions."
        )


def _plot_elasticity_chart(
    elasticity_df: pd.DataFrame,
    recommended_multiplier: float,
) -> plt.Figure:
    """Create a dual-axis Matplotlib figure for conversion probability and expected revenue."""
    fig, ax1 = plt.subplots(figsize=(9, 4.2))

    ax1.plot(
        elasticity_df["multiplier"],
        elasticity_df["expected_revenue"],
        color="#2563EB",
        linewidth=2.4,
        marker="o",
        markersize=4,
        label="Expected Revenue",
    )
    ax1.set_xlabel("Price Multiplier (x Base Cost)")
    ax1.set_ylabel("Expected Revenue (Price × Conversion Prob.)", color="#2563EB")
    ax1.tick_params(axis="y", labelcolor="#2563EB")
    ax1.grid(True, alpha=0.3)

    # Highlight revenue-maximizing multiplier and ML recommended multiplier
    opt_idx = int(elasticity_df["expected_revenue"].idxmax())
    opt_mult = float(elasticity_df.loc[opt_idx, "multiplier"])
    ax1.axvline(
        opt_mult,
        color="#10B981",
        linestyle=":",
        linewidth=1.8,
        label=f"Peak Expected Revenue ({opt_mult:.2f}x)",
    )
    ax1.axvline(
        recommended_multiplier,
        color="#DC2626",
        linestyle="--",
        linewidth=1.8,
        label=f"ML Recommended ({recommended_multiplier:.2f}x)",
    )

    ax2 = ax1.twinx()
    ax2.plot(
        elasticity_df["multiplier"],
        elasticity_df["conversion_probability"] * 100.0,
        color="#F97316",
        linewidth=2.0,
        linestyle="-.",
        label="Conversion Probability (%)",
    )
    ax2.set_ylabel("Estimated Conversion Probability (%)", color="#F97316")
    ax2.tick_params(axis="y", labelcolor="#F97316")
    ax2.set_ylim(0, 105)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="lower left", fontsize=8.5)
    ax1.set_title("Price Elasticity Simulation (0.8x to 2.0x Multiplier)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def render_simulator_page(model) -> None:
    """Render Page 4: Interactive Dynamic Pricing Simulator."""
    st.title("Dynamic Pricing Simulator")
    st.markdown(
        "Adjust booking demand, driver supply, customer profile, and trip details below to "
        "predict the dynamic price, expected revenue, and underlying pricing rationale."
    )

    with st.form("pricing_simulator_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            n_riders = st.number_input(
                "Number of Riders (Demand)",
                min_value=int(INPUT_BOUNDS["Number_of_Riders"][0]),
                max_value=int(INPUT_BOUNDS["Number_of_Riders"][1]),
                value=75,
                step=1,
            )
            n_drivers = st.number_input(
                "Number of Drivers (Supply)",
                min_value=int(INPUT_BOUNDS["Number_of_Drivers"][0]),
                max_value=int(INPUT_BOUNDS["Number_of_Drivers"][1]),
                value=35,
                step=1,
            )
            location = st.selectbox(
                "Location Category",
                options=ALLOWED_CATEGORIES["Location_Category"],
                index=0,
            )
            time_booking = st.selectbox(
                "Time of Booking",
                options=ALLOWED_CATEGORIES["Time_of_Booking"],
                index=2,
            )

        with c2:
            loyalty = st.selectbox(
                "Customer Loyalty Status",
                options=ALLOWED_CATEGORIES["Customer_Loyalty_Status"],
                index=1,
            )
            past_rides = st.number_input(
                "Number of Past Rides",
                min_value=int(INPUT_BOUNDS["Number_of_Past_Rides"][0]),
                max_value=int(INPUT_BOUNDS["Number_of_Past_Rides"][1]),
                value=24,
                step=1,
            )
            avg_ratings = st.slider(
                "Average Customer/Trip Rating",
                min_value=float(INPUT_BOUNDS["Average_Ratings"][0]),
                max_value=float(INPUT_BOUNDS["Average_Ratings"][1]),
                value=4.50,
                step=0.05,
            )

        with c3:
            vehicle_type = st.selectbox(
                "Vehicle Type",
                options=ALLOWED_CATEGORIES["Vehicle_Type"],
                index=0,
            )
            duration = st.number_input(
                "Expected Ride Duration (minutes)",
                min_value=float(INPUT_BOUNDS["Expected_Ride_Duration"][0]),
                max_value=float(INPUT_BOUNDS["Expected_Ride_Duration"][1]),
                value=42.0,
                step=1.0,
            )
            historical_cost = st.number_input(
                "Historical Base Cost of Ride",
                min_value=float(INPUT_BOUNDS["Historical_Cost_of_Ride"][0]),
                max_value=float(INPUT_BOUNDS["Historical_Cost_of_Ride"][1]),
                value=310.0,
                step=5.0,
            )

        submitted = st.form_submit_button("Calculate Optimal Dynamic Price", type="primary")

    booking_payload = {
        "Number_of_Riders": n_riders,
        "Number_of_Drivers": n_drivers,
        "Location_Category": location,
        "Customer_Loyalty_Status": loyalty,
        "Number_of_Past_Rides": past_rides,
        "Average_Ratings": avg_ratings,
        "Time_of_Booking": time_booking,
        "Vehicle_Type": vehicle_type,
        "Expected_Ride_Duration": duration,
        "Historical_Cost_of_Ride": historical_cost,
    }

    if submitted or "last_booking" not in st.session_state:
        st.session_state["last_booking"] = booking_payload

    active_booking = st.session_state["last_booking"]

    try:
        result = predict_dynamic_price(active_booking, model=model)
        elasticity_df = simulate_price_elasticity(active_booking)
    except ValueError as err:
        st.error(f"Invalid input: {err}")
        return

    st.divider()
    st.subheader("Pricing Recommendation & Revenue KPIs")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Recommended Price",
        f"{result['recommended_price']:.2f}",
        delta=f"{result['pct_change']:+.1f}% vs. Base",
    )
    k2.metric("Historical Base Cost", f"{result['base_cost']:.2f}")
    k3.metric("Surge / Discount Multiplier", f"{result['multiplier']:.2f}x")
    k4.metric("Booking Conversion Prob.", f"{result['conversion_probability'] * 100:.1f}%")
    k5.metric("Expected Revenue", f"{result['expected_revenue']:.2f}")

    tier = result["pricing_tier"]
    if tier == "High Demand Surge":
        st.error(f"**Pricing Tier Status:** {tier} (Demand/Supply Ratio: {result['demand_supply_ratio']:.2f}x)")
    elif tier == "Moderate Surge":
        st.warning(f"**Pricing Tier Status:** {tier} (Demand/Supply Ratio: {result['demand_supply_ratio']:.2f}x)")
    elif tier == "Discount / Off-Peak":
        st.success(f"**Pricing Tier Status:** {tier} (Demand/Supply Ratio: {result['demand_supply_ratio']:.2f}x)")
    else:
        st.info(f"**Pricing Tier Status:** {tier} (Demand/Supply Ratio: {result['demand_supply_ratio']:.2f}x)")

    col_reason, col_chart = st.columns([1, 1.35])

    with col_reason:
        st.subheader("Pricing Rationale Drivers")
        for driver in result["rationale_drivers"]:
            st.markdown(f"- {driver}")

        st.markdown(
            f"**Engineered Features Used:** `demand_supply_ratio = {result['demand_supply_ratio']:.2f}`, "
            f"`cost_per_minute = {result['cost_per_minute']:.2f}`"
        )

    with col_chart:
        st.subheader("Price Elasticity & Revenue Curve")
        fig = _plot_elasticity_chart(elasticity_df, recommended_multiplier=result["multiplier"])
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.caption(
        "Disclaimer: The recommended price, conversion probability, and expected revenue are Machine Learning "
        "and elasticity model estimates for analytical decision support — not a live commercial billing guarantee."
    )


def main() -> None:
    """Application entry point with sidebar navigation across 4 pages."""
    if not check_artifacts_ready():
        st.stop()

    model = get_saved_model()
    eda_summary = load_json_report(str(EDA_SUMMARY_FILE))
    eval_results = load_json_report(str(EVAL_RESULTS_FILE))

    st.sidebar.title("PricePulse Navigation")
    st.sidebar.caption("Dynamic Pricing & Revenue Optimization")
    page = st.sidebar.radio(
        "Select Page",
        options=[
            "Home Dashboard",
            "Exploratory Data Analysis",
            "Model Performance",
            "Dynamic Pricing Simulator",
        ],
    )

    st.sidebar.divider()
    st.sidebar.markdown(
        f"**Active Model:** {eval_results['best_model_name']}\n\n"
        f"**Test R²:** {eval_results['models'][eval_results['best_model_name']]['r2_score']:.4f}"
    )

    if page == "Home Dashboard":
        render_home_page(eda_summary, eval_results)
    elif page == "Exploratory Data Analysis":
        render_eda_page(eda_summary)
    elif page == "Model Performance":
        render_model_performance_page(eval_results)
    else:
        render_simulator_page(model)


if __name__ == "__main__":
    main()
