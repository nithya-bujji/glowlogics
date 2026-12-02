"""End-to-end training, evaluation, EDA, and model persistence script for SentinelGuard."""

from __future__ import annotations

import sys
from pathlib import Path

from src.config import (
    DATASET_PATH,
    EDA_SUMMARY_PATH,
    FEATURE_NAMES,
    INSPECTION_REPORT_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    ensure_directories,
)
from src.data_preprocessing import (
    clean_dataset,
    compute_training_statistics,
    inspect_dataset,
    load_dataset,
    save_inspection_report,
    split_features_and_target,
    stratified_split,
)
from src.eda import run_eda
from src.modeling import (
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
    evaluate_model,
    plot_confusion_matrices,
    plot_feature_importances,
    plot_roc_curves,
    save_training_outputs,
    select_best_model,
)


def run_training_pipeline(
    dataset_path: Path = DATASET_PATH,
    models_dir: Path = MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict:
    """Execute the complete leakage-free ML workflow from raw CSV to saved models."""
    ensure_directories()
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("SentinelGuard - Training & Evaluation Pipeline")
    print("=" * 70)

    # 1. Load & inspect raw dataset
    print(f"\n[1/6] Loading dataset from: {dataset_path}")
    raw_df = load_dataset(dataset_path)
    raw_inspection = inspect_dataset(raw_df)
    print(
        f"      Loaded {raw_inspection['rows']:,} rows and {raw_inspection['columns']} columns."
    )
    print(
        f"      Missing values: {raw_inspection['total_missing_values']} | "
        f"Exact duplicate rows: {raw_inspection['duplicate_rows']:,}"
    )
    cls_dist = raw_inspection["class_distribution"]
    print(
        f"      Class 0 (Legitimate): {cls_dist['legitimate_count']:,} "
        f"({cls_dist['legitimate_percentage']:.3f}%) | "
        f"Class 1 (Fraudulent): {cls_dist['fraudulent_count']:,} "
        f"({cls_dist['fraudulent_percentage']:.3f}%)"
    )

    # 2. Clean duplicates and split cleanly (stratified, reproducible)
    print("\n[2/6] Cleaning duplicates & performing stratified train-test split...")
    cleaned_df, cleaning_summary = clean_dataset(raw_df)
    print(
        f"      Removed {cleaning_summary['duplicates_removed']:,} duplicate rows. "
        f"Remaining rows: {cleaning_summary['final_rows']:,}"
    )

    X, y = split_features_and_target(cleaned_df)
    X_train, X_test, y_train, y_test = stratified_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    split_summary = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_fraud_count": int((y_train == 1).sum()),
        "test_fraud_count": int((y_test == 1).sum()),
        "test_size_ratio": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }
    print(
        f"      Train set: {split_summary['train_rows']:,} rows "
        f"({split_summary['train_fraud_count']:,} fraud) | "
        f"Test set: {split_summary['test_rows']:,} rows "
        f"({split_summary['test_fraud_count']:,} fraud)"
    )

    save_inspection_report(
        raw_inspection=raw_inspection,
        cleaning_summary=cleaning_summary,
        split_summary=split_summary,
        output_path=outputs_dir / INSPECTION_REPORT_PATH.name,
    )

    # Compute baseline statistics strictly on training data (no data leakage)
    training_stats = compute_training_statistics(X_train, y_train)

    # 3. Exploratory Data Analysis
    print("\n[3/6] Generating Exploratory Data Analysis (EDA) visualizations...")
    eda_visualizations = run_eda(
        cleaned_df,
        outputs_dir=outputs_dir,
        summary_path=outputs_dir / EDA_SUMMARY_PATH.name,
    )
    print(f"      Saved {len(eda_visualizations)} EDA plots to '{outputs_dir}'.")

    # 4. Train models using training data only
    print("\n[4/6] Training models (Logistic Regression & Random Forest)...")
    lr_pipeline = build_logistic_regression_pipeline(random_state=RANDOM_STATE)
    rf_pipeline = build_random_forest_pipeline(random_state=RANDOM_STATE)

    print("      Fitting Logistic Regression (with StandardScaler + balanced class weights)...")
    lr_pipeline.fit(X_train, y_train)

    print("      Fitting Random Forest Classifier (with balanced class weights)...")
    rf_pipeline.fit(X_train, y_train)

    # 5. Evaluate on untouched test data
    print("\n[5/6] Evaluating both models on untouched test data...")
    lr_metrics, lr_curve = evaluate_model("Logistic Regression", lr_pipeline, X_test, y_test)
    rf_metrics, rf_curve = evaluate_model("Random Forest", rf_pipeline, X_test, y_test)

    eval_results = [lr_metrics, rf_metrics]
    curve_data = {
        "Logistic Regression": lr_curve,
        "Random Forest": rf_curve,
    }

    for res in eval_results:
        print(
            f"      {res['model_name']:<20} | "
            f"Acc: {res['accuracy']:.4f} | "
            f"Prec: {res['precision']:.4f} | "
            f"Rec: {res['recall']:.4f} | "
            f"F1: {res['f1_score']:.4f} | "
            f"ROC-AUC: {res['roc_auc']:.4f}"
        )

    plot_confusion_matrices(eval_results, outputs_dir=outputs_dir)
    plot_roc_curves(curve_data, outputs_dir=outputs_dir)
    feature_importances = plot_feature_importances(
        lr_pipeline, rf_pipeline, feature_names=FEATURE_NAMES, outputs_dir=outputs_dir
    )

    # 6. Select final model and save with Joblib
    print("\n[6/6] Selecting best model and saving Joblib artifacts...")
    best_model_name, selection_reason = select_best_model(eval_results)
    saved_paths = save_training_outputs(
        pipelines={
            "Logistic Regression": lr_pipeline,
            "Random Forest": rf_pipeline,
        },
        eval_results=eval_results,
        curve_data=curve_data,
        feature_importances=feature_importances,
        training_stats=training_stats,
        best_model_name=best_model_name,
        selection_reason=selection_reason,
        models_dir=models_dir,
        outputs_dir=outputs_dir,
    )

    print(f"      Selected Final Model: {best_model_name}")
    print(f"      Reason: {selection_reason}")
    print(f"      Saved final model bundle to: {saved_paths['final_model']}")
    print("\nTraining pipeline completed successfully!")
    return {
        "best_model_name": best_model_name,
        "eval_results": eval_results,
        "saved_paths": saved_paths,
    }


def main() -> int:
    """CLI entry point for model training."""
    try:
        run_training_pipeline()
        return 0
    except FileNotFoundError as exc:
        print(f"\n[DATASET REQUIRED]\n{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[TRAINING ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
