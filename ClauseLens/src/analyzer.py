import re
import json
import numpy as np
import joblib
from sklearn.metrics.pairwise import cosine_similarity
from src.pipeline import (
    MODELS_DIR,
    REDLINE_PLAYBOOK,
    RISK_LEVELS,
)

HIGH_RISK_PHRASES = [
    "zero liability", "uncapped", "unlimited indemnification", "without monetary cap",
    "perpetual", "forever", "without restriction", "automatically renews",
    "180 days", "24 hours notice", "zero refund", "irrevocably assigns",
    "5% monthly", "35%", "non-refundable", "waives all rights", "100% of arbitration",
]


def load_artifacts():
    cat_bundle = joblib.load(MODELS_DIR / "clause_classifier.joblib")
    risk_bundle = joblib.load(MODELS_DIR / "risk_scorer.joblib")
    search_bundle = joblib.load(MODELS_DIR / "tfidf_search_index.joblib")
    return cat_bundle, risk_bundle, search_bundle


def explain_clause(clause_text: str, cat_bundle=None, risk_bundle=None) -> dict:
    if cat_bundle is None or risk_bundle is None:
        cat_bundle, risk_bundle, _ = load_artifacts()

    X_cat = cat_bundle["vectorizer"].transform([clause_text])
    cat_probs = cat_bundle["classifier"].predict_proba(X_cat)[0]
    cat_classes = cat_bundle["classifier"].classes_
    best_cat_idx = int(np.argmax(cat_probs))
    pred_category = str(cat_classes[best_cat_idx])
    cat_conf = float(cat_probs[best_cat_idx])

    X_risk = risk_bundle["vectorizer"].transform([clause_text])
    risk_probs = risk_bundle["classifier"].predict_proba(X_risk)[0]
    risk_classes = risk_bundle["classifier"].classes_
    best_risk_idx = int(np.argmax(risk_probs))
    pred_risk = str(risk_classes[best_risk_idx])
    risk_conf = float(risk_probs[best_risk_idx])

    word_vec = cat_bundle["vectorizer"].transformer_list[0][1]
    word_names = word_vec.get_feature_names_out()
    interp_idx = list(cat_bundle["interpretable"].classes_).index(pred_category)
    coefs = cat_bundle["interpretable"].coef_[interp_idx][: len(word_names)]
    x_word = word_vec.transform([clause_text]).toarray()[0]
    contrib = x_word * coefs
    nz = np.where(contrib > 0)[0]
    top_nz = nz[np.argsort(contrib[nz])[::-1][:6]]
    top_triggers = [
        {"term": str(word_names[i]), "contribution": round(float(contrib[i]), 4)}
        for i in top_nz
    ]

    lower_text = clause_text.lower()
    red_flags = [p for p in HIGH_RISK_PHRASES if p in lower_text]
    redline = REDLINE_PLAYBOOK.get(
        (pred_category, pred_risk),
        "Clause aligns with balanced market-standard terms; no redline modification required.",
    )

    return {
        "clause_text": clause_text.strip(),
        "predicted_category": pred_category,
        "category_confidence": round(cat_conf, 4),
        "predicted_risk": pred_risk,
        "risk_confidence": round(risk_conf, 4),
        "risk_probabilities": {str(c): round(float(p), 4) for c, p in zip(risk_classes, risk_probs)},
        "top_ngram_triggers": top_triggers,
        "detected_red_flags": red_flags,
        "redline_suggestion": redline,
    }


def analyze_full_contract(contract_text: str) -> dict:
    cat_bundle, risk_bundle, _ = load_artifacts()
    raw_chunks = [c.strip() for c in re.split(r"\n\s*\n|\r\n\s*\r\n", contract_text.strip()) if len(c.strip()) > 20]
    if not raw_chunks:
        raw_chunks = [s.strip() for s in contract_text.split(".") if len(s.strip()) > 20]

    analyzed = [explain_clause(chunk, cat_bundle, risk_bundle) for chunk in raw_chunks]
    weights = {"High Risk": 90, "Medium Risk": 50, "Low Risk": 15}
    overall_score = round(float(np.mean([weights[a["predicted_risk"]] for a in analyzed])), 1) if analyzed else 0.0

    high_count = sum(1 for a in analyzed if a["predicted_risk"] == "High Risk")
    med_count = sum(1 for a in analyzed if a["predicted_risk"] == "Medium Risk")
    low_count = sum(1 for a in analyzed if a["predicted_risk"] == "Low Risk")

    return {
        "total_clauses": len(analyzed),
        "overall_risk_score": overall_score,
        "high_risk_count": high_count,
        "medium_risk_count": med_count,
        "low_risk_count": low_count,
        "clauses": analyzed,
    }


def semantic_clause_search(query: str, top_k: int = 5) -> list:
    _, _, search_bundle = load_artifacts()
    q_vec = search_bundle["vectorizer"].transform([query])
    sims = cosine_similarity(q_vec, search_bundle["matrix"])[0]
    top_idx = np.argsort(sims)[::-1][:top_k]
    results = []
    for idx in top_idx:
        rec = dict(search_bundle["records"][int(idx)])
        rec["similarity_score"] = round(float(sims[int(idx)]), 4)
        results.append(rec)
    return results
