# SentinelGuard — Banking Fraud Detection & Explainable Risk Scoring System

## 1. Abstract

**SentinelGuard** is a beginner-friendly, end-to-end Machine Learning application designed to analyze credit card transaction records, predict whether a transaction is likely legitimate or potentially fraudulent, estimate a fraud risk probability, and explain which features contributed most to the risk score. Built using Python, Scikit-learn, Pandas, Matplotlib, Seaborn, Joblib, and Streamlit, it demonstrates a leakage-free supervised classification workflow on highly imbalanced financial data.

> **Disclaimer:** SentinelGuard is an educational prototype for fraud detection and risk analysis. It is **not** a real banking payment-blocking system and cannot guarantee fraud prevention.

---

## 2. Problem Statement

Digital banking and card payments process millions of transactions daily, where fraudulent transactions represent a tiny fraction (typically under 0.2%) of total activity. Detecting fraud requires models that:
- Handle extreme class imbalance without simply predicting "legitimate" for every transaction.
- Avoid data leakage during preprocessing and evaluation.
- Provide interpretable risk scores and feature-level explanations rather than opaque yes/no answers.

---

## 3. Objectives

1. Load, inspect, and clean the Kaggle Credit Card Fraud Detection dataset without data leakage.
2. Perform Exploratory Data Analysis (EDA) to understand class imbalance, amount distributions, time patterns, and feature correlations.
3. Train and compare **Logistic Regression** (with feature scaling) and **Random Forest Classifier** using class-weighted learning on the same stratified train-test split.
4. Evaluate models honestly on untouched test data using **Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrices, and ROC Curves**.
5. Save the trained pipelines using **Joblib** and load them inside a **Streamlit** dashboard for interactive, explainable transaction risk scoring.

---

## 4. Technologies Used

- **Python** (3.10+)
- **Pandas & NumPy** — Data loading, cleaning, and numerical computation
- **Scikit-learn** — Leakage-free pipelines, imputation, scaling, stratified splitting, Logistic Regression, Random Forest, and evaluation metrics
- **Matplotlib & Seaborn** — EDA plots, confusion matrices, ROC curves, and feature importance charts
- **Joblib** — Model and pipeline persistence
- **Streamlit** — Interactive web dashboard

---

## 5. Dataset Source & Download Instructions

This project uses the publicly available **Kaggle Credit Card Fraud Detection** dataset:
- **URL:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- **Features:**
  - `Time`: Seconds elapsed between each transaction and the first transaction
  - `V1` to `V28`: Anonymized numerical PCA-transformed features
  - `Amount`: Transaction amount
  - `Class`: Target label (`0` = Legitimate, `1` = Fraudulent)

### How to Place the Dataset
1. Open https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and sign in to Kaggle.
2. Click **Download** to download `archive.zip`.
3. Extract `creditcard.csv` from the archive.
4. Place `creditcard.csv` directly inside the `data/` folder:
   ```text
   SentinelGuard/data/creditcard.csv
   ```

---

## 6. Folder Structure

```text
SentinelGuard/
├── app.py                      # Streamlit web dashboard (loads saved models, never retrains on startup)
├── train_model.py              # CLI script to run EDA, preprocessing, training, evaluation, and model saving
├── requirements.txt            # Required Python libraries
├── README.md                   # Project documentation
├── data/
│   └── DATASET_INSTRUCTIONS.txt
├── models/                     # Saved .joblib model pipelines and final model bundle
├── outputs/                    # Saved EDA plots, confusion matrices, ROC curves, and evaluation JSON/CSV
├── src/
│   ├── __init__.py
│   ├── config.py               # Central paths, feature schema, random seed, thresholds
│   ├── data_preprocessing.py   # Loading, inspection, deduplication, stratified split, input validation
│   ├── eda.py                  # EDA visualizations and summary JSON
│   ├── modeling.py             # Pipelines, training, evaluation, model selection, Joblib save/load
│   └── explainability.py       # Feature-level explainable risk scoring per transaction
└── tests/
    ├── __init__.py
    └── test_pipeline.py        # Unit and integration tests
```

---

## 7. Installation Instructions

Open a terminal inside the `SentinelGuard` project folder and run:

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

Install all required dependencies:

```bash
pip install -r requirements.txt
```

---

## 8. Model Training Instructions

Once `data/creditcard.csv` is in place, run:

```bash
python train_model.py
```

This script will:
1. Load and inspect `data/creditcard.csv`
2. Remove exact duplicate rows and perform an 80/20 stratified split (`random_state=42`)
3. Generate and save EDA charts in `outputs/`
4. Train Logistic Regression and Random Forest pipelines on training data only
5. Evaluate both models on untouched test data and save plots + metrics in `outputs/`
6. Select the final model based on actual evaluation metrics and save `.joblib` files in `models/`

---

## 9. Application Launch Instructions

After training completes, launch the Streamlit dashboard:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal (usually `http://localhost:8501`) in your web browser.

---

## 10. Machine Learning Workflow

1. **Data Inspection & Cleaning:** Check data types, missing values, class balance, and remove exact duplicate rows before splitting so identical rows never appear in both train and test sets.
2. **Stratified Train-Test Split:** Preserve the exact fraud-to-legitimate ratio across training (80%) and testing (20%) sets with `random_state=42`.
3. **Leakage-Free Preprocessing:** All imputation (`SimpleImputer`) and feature scaling (`StandardScaler` for Logistic Regression) are wrapped inside Scikit-learn `Pipeline` objects fitted **only** on `X_train`.
4. **Class Imbalance Handling:** Both models use `class_weight="balanced"` so misclassifying rare fraud cases carries higher penalty during training without leaking synthetic samples across splits.
5. **Explainable Risk Scoring:** For every predicted transaction, SentinelGuard reports the fraud probability, risk tier (`Low`, `Moderate`, `High`), and top contributing/anomalous features relative to training baselines.

---

## 11. Model Evaluation

Because fraud accounts for under 0.2% of transactions, **Accuracy alone is misleading** (predicting every transaction as legitimate achieves >99.8% accuracy while catching 0% of fraud). Therefore, SentinelGuard evaluates:
- **Precision:** Out of all transactions flagged as fraud, how many are truly fraudulent?
- **Recall:** Out of all actual fraudulent transactions, how many did the model catch?
- **F1-Score:** Harmonic mean balancing Precision and Recall.
- **ROC-AUC:** Measures how well the model ranks fraudulent transactions above legitimate ones across thresholds.
- **Confusion Matrix & ROC Curve:** Visual breakdown of True/False Positives and Negatives.

The final model is selected programmatically from the real test-set evaluation results (prioritizing F1-score, ROC-AUC, and Recall) and documented in `outputs/evaluation_results.json`.

---

## 12. Project Limitations

- **Anonymized Features:** `V1`–`V28` are PCA-transformed components, so real-world business attributes (merchant category, cardholder location, device ID) are not directly visible.
- **Static Historical Data:** Trained on a historical 2-day European cardholder dataset; fraud patterns evolve over time (concept drift).
- **Prototype Scope:** Runs locally for analysis and demonstration; not designed for real-time banking authorization or payment blocking.

---

## 13. Future Enhancements

- Precision-Recall curve threshold tuning to optimize fraud alert thresholds for specific business costs.
- Batch CSV transaction upload in the Streamlit dashboard for bulk risk scoring.
- Model drift monitoring and periodic retraining pipelines as new labeled transactions arrive.
- Cost-sensitive evaluation incorporating average fraud loss vs manual review cost.
