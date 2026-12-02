# PricePulse — Dynamic Pricing & Revenue Optimization Engine

## 1. Abstract

**PricePulse** is a beginner-friendly, end-to-end Machine Learning application that analyzes ride-sharing demand, driver supply, customer loyalty, and trip attributes to predict an optimal dynamic ride fare (`Adjusted_Ride_Cost`). Beyond predicting a price, PricePulse computes the surge/discount multiplier, pricing tier status, estimated booking conversion probability, expected revenue, price elasticity simulation curve, and plain-English pricing rationale drivers inside an interactive **Streamlit** dashboard.

> **Disclaimer:** PricePulse is an educational prototype for dynamic pricing analysis and simulation. It is **not** a live commercial billing engine or payment guarantee.

---

## 2. Problem Statement

On-demand mobility and service marketplaces experience constant fluctuations in rider demand and driver availability across hours and locations. Fixed pricing creates two problems:
- **Under-pricing during peak demand** causes missed revenue and reduces driver incentives when riders outnumber drivers.
- **Over-pricing during off-peak periods** lowers booking conversion rates and leaves drivers idle.

Solving this requires a supervised Machine Learning system that learns nonlinear pricing patterns without data leakage and explains *why* a price changed.

---

## 3. Objectives

1. Load, inspect, and clean a Ride-Sharing Dynamic Pricing dataset (`dynamic_pricing.csv`), or deterministically generate an 8,000-row benchmark dataset (`seed=42`) if absent.
2. Engineer reusable domain features (`demand_supply_ratio` and `cost_per_minute`) consistently for both training and inference.
3. Perform Exploratory Data Analysis (EDA) and save clear visualizations and summary statistics.
4. Train and compare **Ridge Regression**, **Random Forest Regressor**, and **Gradient Boosting Regressor** using leakage-free Scikit-learn `Pipeline` objects on the same 80/20 train-test split.
5. Evaluate all models honestly on untouched test data using **R² Score**, **RMSE**, and **MAE**, automatically selecting the best model by highest test R² score.
6. Persist the trained models with **Joblib** and serve real-time pricing predictions and elasticity simulations in a 4-page **Streamlit** web application.

---

## 4. Technologies Used

- **Python** (3.10+)
- **Pandas & NumPy** — Data loading, cleaning, feature engineering, and numerical simulation
- **Scikit-learn** — Leakage-free `ColumnTransformer` preprocessing (`StandardScaler`, `OneHotEncoder`), `Pipeline`, regression models, and evaluation metrics
- **Matplotlib & Seaborn** — EDA plots, Actual vs. Predicted charts, feature importance charts, and elasticity simulation curves
- **Joblib** — Saving and loading trained Scikit-learn pipelines
- **Streamlit** — Interactive multi-page web dashboard
- **Pytest** — Automated unit and integration testing

---

## 5. Dataset Schema & Instructions

Expected file location: `PricePulse/data/dynamic_pricing.csv`

| Column | Type | Description |
| :--- | :--- | :--- |
| `Number_of_Riders` | Numeric | Active riders requesting rides |
| `Number_of_Drivers` | Numeric | Available drivers nearby |
| `Location_Category` | Categorical | `Urban`, `Suburban`, or `Rural` |
| `Customer_Loyalty_Status` | Categorical | `Regular`, `Silver`, or `Gold` |
| `Number_of_Past_Rides` | Numeric | Customer's completed past rides |
| `Average_Ratings` | Numeric | Customer/trip rating (1.0 – 5.0) |
| `Time_of_Booking` | Categorical | `Morning`, `Afternoon`, `Evening`, or `Night` |
| `Vehicle_Type` | Categorical | `Economy` or `Premium` |
| `Expected_Ride_Duration` | Numeric | Estimated trip duration in minutes |
| `Historical_Cost_of_Ride` | Numeric | Baseline fare before dynamic adjustment |
| `Adjusted_Ride_Cost` | Target | Dynamic adjusted ride fare |

If `PricePulse/data/dynamic_pricing.csv` is not present when training starts, `train_model.py` deterministically generates a realistic 8,000-row benchmark dataset (`seed=42`, < 1 MB) and saves it to `PricePulse/data/dynamic_pricing.csv`. See `data/DATASET_INSTRUCTIONS.txt` for details on using a custom CSV.

---

## 6. Folder Structure

```text
PricePulse/
├── app.py                      # 4-page Streamlit dashboard (loads saved models, never retrains on startup)
├── train_model.py              # CLI training script (data prep, EDA, training, evaluation, saving)
├── requirements.txt            # Cross-platform Python dependencies
├── README.md                   # Project documentation
├── data/
│   ├── DATASET_INSTRUCTIONS.txt
│   └── dynamic_pricing.csv     # Generated benchmark or user-provided dataset
├── models/
│   ├── ridge_model.joblib
│   ├── random_forest.joblib
│   ├── gradient_boosting.joblib
│   └── final_pricing_model.joblib
├── outputs/
│   ├── price_distribution.png
│   ├── demand_supply_surge.png
│   ├── time_location_pricing.png
│   ├── correlation_heatmap.png
│   ├── eda_summary.json
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   └── evaluation_results.json
├── src/
│   ├── __init__.py
│   ├── config.py               # Central paths, schema, bounds, random seed
│   ├── data_preprocessing.py   # Benchmark generator, cleaning, feature engineering, preprocessor
│   ├── eda.py                  # EDA visualizations and summary JSON
│   ├── modeling.py             # Pipelines, training, evaluation, best-model selection, Joblib export
│   └── pricing_engine.py       # Inference, conversion probability, rationale, elasticity simulation
└── tests/
    ├── __init__.py
    └── test_pipeline.py        # Automated unit and integration tests
```

---

## 7. Installation Instructions

Open a terminal inside the `PricePulse/` directory and create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Windows (Command Prompt):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 8. Model Training Instructions

Run the training pipeline from inside `PricePulse/`:

```bash
python train_model.py
```

This script:
1. Loads `data/dynamic_pricing.csv` (or generates the 8,000-row benchmark CSV if missing).
2. Cleans duplicates and inspects missing values.
3. Generates the 4 EDA plots and `outputs/eda_summary.json`.
4. Splits data 80/20 (`random_state=42`) before fitting any scaler or encoder.
5. Trains Ridge Regression, Random Forest Regressor, and Gradient Boosting Regressor.
6. Evaluates all models on the untouched test set, saves all `.joblib` artifacts to `models/`, and writes `outputs/evaluation_results.json` + evaluation charts.

To run the automated test suite:

```bash
pytest -v
```

---

## 9. Application Launch Instructions

After running `train_model.py`, launch the Streamlit dashboard from inside `PricePulse/`:

```bash
streamlit run app.py
```

The app loads the persisted `models/final_pricing_model.joblib` and `outputs/` files via `pathlib.Path(__file__).resolve()` without retraining on startup.

---

## 10. Machine Learning Workflow

1. **Leakage Prevention:** Splitting happens *before* fitting `StandardScaler` or `OneHotEncoder`. Each model uses a Scikit-learn `Pipeline` whose `ColumnTransformer` learns statistics strictly from the 80% training split.
2. **Consistent Feature Engineering:** The helper function `engineer_features()` in `src/data_preprocessing.py` computes `demand_supply_ratio` and `cost_per_minute` identically during training, testing, and live simulation.
3. **Model Selection:** All three models are compared on the exact same 20% test split, and the model with the highest test **R² Score** is saved as `models/final_pricing_model.joblib`.

---

## 11. Model Evaluation

PricePulse evaluates each regressor using three complementary metrics:
- **R² Score (Coefficient of Determination):** Measures how much variance in `Adjusted_Ride_Cost` the model explains.
- **RMSE (Root Mean Squared Error):** Measures prediction error in currency units while penalizing large surge-pricing errors more heavily.
- **MAE (Mean Absolute Error):** Measures the average absolute error per ride in intuitive currency terms.

Exact evaluation results from your dataset run are saved to `outputs/evaluation_results.json` and displayed on the **Model Performance** page of the Streamlit app.

---

## 12. Project Limitations

- **Simulation vs. Live Marketplace:** Booking conversion probability and expected revenue use a smooth analytical price-elasticity curve rather than live A/B test clickstream logs.
- **Static Snapshot:** Models are trained offline on historical/benchmark CSV records and do not automatically update from real-time streaming rides.
- **Feature Scope:** External real-world factors such as weather, local events, traffic incidents, or competitor pricing are not included in the 11-column schema.

---

## 13. Future Enhancements

- Integrate real-world ride-sharing datasets and time-series demand forecasting.
- Calibrate conversion probability curves using historical booking acceptance logs (`accepted = 0/1`).
- Add batch CSV pricing simulation upload in the Streamlit app.
- Add SHAP or permutation-importance explanations per individual booking prediction.
