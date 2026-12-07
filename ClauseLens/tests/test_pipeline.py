import json
from src.pipeline import CLAUSE_CATEGORIES, RISK_LEVELS, generate_synthetic_contracts, train_and_evaluate, OUTPUTS_DIR, MODELS_DIR
from src.analyzer import explain_clause, analyze_full_contract, semantic_clause_search


def test_synthetic_dataset_generation_and_balance():
    df = generate_synthetic_contracts(n_samples=360, seed=42)
    assert len(df) == 360
    assert set(df["clause_category"].unique()) == set(CLAUSE_CATEGORIES)
    assert set(df["risk_level"].unique()) == set(RISK_LEVELS)


def test_training_pipeline_meets_accuracy_thresholds():
    results = train_and_evaluate(seed=42)
    assert results["category_accuracy"] >= 0.92
    assert results["category_macro_f1"] >= 0.92
    assert results["risk_accuracy"] >= 0.92
    assert (MODELS_DIR / "clause_classifier.joblib").exists()
    assert (MODELS_DIR / "risk_scorer.joblib").exists()
    assert (OUTPUTS_DIR / "confusion_matrix.png").exists()


def test_single_clause_explainability_and_redflags():
    clause = "Vendor shall have zero liability for any data breach while Customer assumes uncapped indemnification liability."
    res = explain_clause(clause)
    assert res["predicted_category"] == "Indemnification & Liability"
    assert res["predicted_risk"] == "High Risk"
    assert len(res["top_ngram_triggers"]) > 0
    assert "uncapped" in res["detected_red_flags"]


def test_low_risk_clause_classification():
    clause = "Undisputed invoices shall be paid within thirty days (Net-30) of receipt and Provider guarantees 99.9% monthly uptime."
    res = explain_clause(clause)
    assert res["predicted_category"] == "Payment & SLA Penalties"
    assert res["predicted_risk"] == "Low Risk"


def test_full_contract_parser_and_risk_scoring():
    contract = (
        "Vendor shall have zero liability for any data breach whereas Customer shall indemnify Vendor on an uncapped basis.\n\n"
        "Each party shall protect Confidential Information using reasonable care for three years post-termination."
    )
    audit = analyze_full_contract(contract)
    assert audit["total_clauses"] == 2
    assert audit["high_risk_count"] >= 1
    assert 0 <= audit["overall_risk_score"] <= 100


def test_semantic_clause_search_returns_relevant_hits():
    hits = semantic_clause_search("automatic renewal notice period termination", top_k=3)
    assert len(hits) == 3
    assert hits[0]["similarity_score"] >= hits[1]["similarity_score"]
    assert hits[0]["clause_category"] == "Termination & Renewal"


def test_evaluation_json_schema():
    data = json.loads((OUTPUTS_DIR / "evaluation_results.json").read_text(encoding="utf-8"))
    assert "category_accuracy" in data
    assert "risk_macro_f1" in data
