"""Unit and integration tests verifying SentinelGuard pipeline logic without data leakage."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import EXPECTED_COLUMNS, FEATURE_NAMES
from src.data_preprocessing import (
    clean_dataset,
    compute_training_statistics,
    inspect_dataset,
    load_dataset,
    split_features_and_target,
    stratified_split,
    validate_transaction_input,
)
from src.explainability import explain_transaction_risk
from src.modeling import (
    load_final_model_bundle,
    predict_transaction,
)
from train_model import run_training_pipeline


def _make_unit_test_dataframe(n_legit: int = 160, n_fraud: int = 20) -> pd.DataFrame:
    """Create a small deterministic DataFrame in-memory for code verification tests."""
    rng = np.random.default_rng(42)
    legit_rows = rng.normal(loc=0.0, scale=1.0, size=(n_legit, len(FEATURE_NAMES)))
    fraud_rows = rng.normal(loc=2.5, scale=1.2, size=(n_fraud, len(FEATURE_NAMES)))

    data = np.vstack([legit_rows, fraud_rows])
    df = pd.DataFrame(data, columns=FEATURE_NAMES)
    df["Time"] = np.abs(df["Time"]) * 1000.0
    df["Amount"] = np.abs(df["Amount"]) * 50.0
    df["Class"] = [0] * n_legit + [1] * n_fraud
    return df[EXPECTED_COLUMNS]


class TestSentinelGuardPipeline(unittest.TestCase):
    """Verify preprocessing, validation, training, saving, loading, and prediction."""

    def test_missing_dataset_raises_clear_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_dataset(Path("nonexistent_dir/missing_creditcard.csv"))

    def test_clean_dataset_removes_exact_duplicates(self) -> None:
        df = _make_unit_test_dataframe(20, 5)
        df_with_dups = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)

        inspection = inspect_dataset(df_with_dups)
        self.assertEqual(inspection["duplicate_rows"], 2)

        cleaned, summary = clean_dataset(df_with_dups)
        self.assertEqual(summary["duplicates_removed"], 2)
        self.assertEqual(len(cleaned), len(df))

    def test_stratified_split_preserves_class_ratio(self) -> None:
        df = _make_unit_test_dataframe(100, 20)
        X, y = split_features_and_target(df)
        X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2, random_state=42)

        self.assertEqual(list(X_train.columns), FEATURE_NAMES)
        self.assertEqual(int((y_train == 1).sum()), 16)
        self.assertEqual(int((y_test == 1).sum()), 4)

        stats = compute_training_statistics(X_train, y_train)
        self.assertIn("overall", stats)
        self.assertIn("legitimate_baseline", stats)

    def test_input_validation_and_feature_ordering(self) -> None:
        # Provide features in reversed order to verify canonical reordering
        reversed_payload = {feat: 1.0 for feat in reversed(FEATURE_NAMES)}
        is_valid, errors, ordered_df = validate_transaction_input(reversed_payload)
        self.assertTrue(is_valid)
        self.assertEqual(errors, [])
        self.assertIsNotNone(ordered_df)
        self.assertEqual(list(ordered_df.columns), FEATURE_NAMES)

        # Reject negative Amount and NaN
        bad_payload = dict(reversed_payload)
        bad_payload["Amount"] = -5.0
        bad_payload["V1"] = float("nan")
        is_valid_bad, errors_bad, ordered_bad = validate_transaction_input(bad_payload)
        self.assertFalse(is_valid_bad)
        self.assertIsNone(ordered_bad)
        self.assertGreaterEqual(len(errors_bad), 2)

    def test_end_to_end_training_saving_loading_and_prediction(self) -> None:
        df = _make_unit_test_dataframe(160, 20)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            csv_path = tmp_path / "creditcard.csv"
            models_dir = tmp_path / "models"
            outputs_dir = tmp_path / "outputs"
            df.to_csv(csv_path, index=False)

            result = run_training_pipeline(
                dataset_path=csv_path,
                models_dir=models_dir,
                outputs_dir=outputs_dir,
            )

            self.assertIn(result["best_model_name"], {"Logistic Regression", "Random Forest"})
            self.assertTrue((models_dir / "logistic_regression.joblib").exists())
            self.assertTrue((models_dir / "random_forest.joblib").exists())
            self.assertTrue((models_dir / "final_model.joblib").exists())
            self.assertTrue((outputs_dir / "evaluation_results.json").exists())
            self.assertTrue((outputs_dir / "model_comparison.csv").exists())
            self.assertTrue((outputs_dir / "confusion_matrices.png").exists())
            self.assertTrue((outputs_dir / "roc_curves.png").exists())
            self.assertTrue((outputs_dir / "class_distribution.png").exists())

            bundle = load_final_model_bundle(models_dir / "final_model.joblib")
            sample_input = {feat: float(df.iloc[-1][feat]) for feat in FEATURE_NAMES}
            ok, errs, ordered_df = validate_transaction_input(sample_input)
            self.assertTrue(ok)
            self.assertEqual(errs, [])

            prediction = predict_transaction(bundle, ordered_df)
            self.assertIn(prediction["predicted_class"], {0, 1})
            self.assertGreaterEqual(prediction["fraud_probability"], 0.0)
            self.assertLessEqual(prediction["fraud_probability"], 1.0)
            self.assertIn(prediction["status"], {"Likely Legitimate", "Potentially Fraudulent"})

            explanations = explain_transaction_risk(bundle, ordered_df, top_n=5)
            self.assertEqual(len(explanations), 5)
            self.assertIn("feature", explanations[0])


if __name__ == "__main__":
    unittest.main()
