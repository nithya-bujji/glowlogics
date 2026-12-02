"""End-to-end CLI training script for PricePulse — Dynamic Pricing & Revenue Optimization Engine."""

from __future__ import annotations

from src.config import DATASET_PATH, MODELS_DIR, OUTPUTS_DIR, RANDOM_STATE, TEST_SIZE
from src.data_preprocessing import (
    create_train_test_split,
    inspect_and_clean_data,
    load_dataset,
)
from src.eda import run_eda
from src.modeling import train_and_evaluate


def main() -> None:
    """Run data loading, inspection, EDA, leakage-free splitting, model training, and saving."""
    print("=" * 68)
    print("PricePulse — Dynamic Pricing & Revenue Optimization Training Pipeline")
    print("=" * 68)

    dataset_existed = DATASET_PATH.exists()
    df_raw = load_dataset(dataset_path=DATASET_PATH, generate_if_missing=True)
    if not dataset_existed:
        print(f"[1/5] Generated deterministic benchmark dataset -> {DATASET_PATH}")
    else:
        print(f"[1/5] Loaded existing dataset -> {DATASET_PATH}")

    file_size_kb = DATASET_PATH.stat().st_size / 1024.0
    print(f"      Dataset file size: {file_size_kb:.1f} KB | Raw rows: {len(df_raw)}")

    df_clean, inspection_report = inspect_and_clean_data(df_raw)
    print(
        f"[2/5] Data inspection complete: {inspection_report['cleaned_row_count']} clean rows "
        f"(duplicates removed: {inspection_report['duplicate_rows_removed']}, "
        f"missing values found: {inspection_report['total_missing_values']})"
    )

    eda_summary = run_eda(df_clean, inspection_report=inspection_report, outputs_dir=OUTPUTS_DIR)
    print(
        f"[3/5] EDA plots & summary saved to {OUTPUTS_DIR} "
        f"(avg base cost: {eda_summary['pricing_overview']['avg_historical_cost']}, "
        f"avg dynamic cost: {eda_summary['pricing_overview']['avg_adjusted_cost']})"
    )

    X_train, X_test, y_train, y_test = create_train_test_split(
        df_clean,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    print(
        f"[4/5] Leakage-free 80/20 split complete (seed={RANDOM_STATE}): "
        f"{len(X_train)} train rows / {len(X_test)} test rows"
    )

    eval_results = train_and_evaluate(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        models_dir=MODELS_DIR,
        outputs_dir=OUTPUTS_DIR,
    )

    print("[5/5] Model evaluation on untouched test set:")
    for model_name, metrics in eval_results["models"].items():
        print(
            f"      - {model_name:<28} | R²: {metrics['r2_score']:.4f} | "
            f"RMSE: {metrics['rmse']:.2f} | MAE: {metrics['mae']:.2f}"
        )

    print(f"\nBest Selected Model: {eval_results['best_model_name']}")
    print(f"Saved model pipelines to: {MODELS_DIR}")
    print(f"Saved evaluation results & plots to: {OUTPUTS_DIR}")
    print("=" * 68)


if __name__ == "__main__":
    main()
