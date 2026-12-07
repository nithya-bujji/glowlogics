import json
import streamlit as st
import pandas as pd
from src.pipeline import OUTPUTS_DIR, MODELS_DIR, train_and_evaluate
from src.analyzer import explain_clause, analyze_full_contract, semantic_clause_search

st.set_page_config(page_title="ClauseLens — Legal Contract Intelligence", page_icon="⚖️", layout="wide")

if not (MODELS_DIR / "clause_classifier.joblib").exists():
    with st.spinner("Initializing ClauseLens NLP models..."):
        train_and_evaluate()

eval_data = json.loads((OUTPUTS_DIR / "evaluation_results.json").read_text(encoding="utf-8"))
eda_data = json.loads((OUTPUTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))

with st.sidebar:
    st.markdown("### ⚖️ ClauseLens Metrics")
    st.metric("Category Test Accuracy", f"{eval_data['category_accuracy']*100:.2f}%")
    st.metric("Category Macro-F1", f"{eval_data['category_macro_f1']:.4f}")
    st.metric("Risk Scorer Accuracy", f"{eval_data['risk_accuracy']*100:.2f}%")
    st.metric("Indexed Clauses", eda_data["total_clauses"])
    st.divider()
    st.caption("DISCLAIMER: ClauseLens is an AI contract triage & educational prototype. Outputs do not constitute formal legal advice.")

st.title("⚖️ ClauseLens — Explainable Legal & Contract Intelligence Assistant")
st.caption("Multi-Task TF-IDF + Calibrated Linear NLP • Token-Level N-Gram Explainability • Automated Redline Playbook")

tab1, tab2, tab3 = st.tabs([
    "📄 Full Contract Risk Audit",
    "🔍 Single Clause & Semantic Search",
    "📊 Model Performance & N-Gram Explainability",
])

SAMPLE_CONTRACTS = {
    "High-Risk Vendor SaaS MSA": (
        "Vendor shall have zero liability for any data breach, gross negligence, or willful misconduct, whereas Customer shall indemnify Vendor on an uncapped basis for all third-party claims.\n\n"
        "This Agreement automatically renews for successive twenty-four month terms unless Customer gives written notice at least 180 days prior, with zero refund upon early cancellation.\n\n"
        "All invoices are due within five days of receipt; overdue balances accrue 5% monthly compound interest, and Provider disclaims all uptime guarantees or SLA service credits."
    ),
    "Balanced Mutual Enterprise Agreement": (
        "Neither party shall be liable for indirect, incidental, special, or consequential damages, and each party's aggregate liability is mutually capped at twelve months of fees paid.\n\n"
        "Both parties mutually agree to protect Confidential Information using reasonable care for three years post-termination, excluding public, prior-known, or independently developed data.\n\n"
        "Undisputed invoices shall be paid within thirty days (Net-30) of receipt; Provider guarantees 99.9% monthly service availability and shall issue tiered SLA service credits up to 25%."
    ),
}

with tab1:
    choice = st.selectbox("Load Sample Contract or Paste Custom Text Below:", ["Custom Contract"] + list(SAMPLE_CONTRACTS.keys()))
    default_txt = SAMPLE_CONTRACTS.get(choice, SAMPLE_CONTRACTS["High-Risk Vendor SaaS MSA"])
    contract_input = st.text_area("Contract Clauses (separate clauses with a blank line):", value=default_txt, height=180)

    if st.button("Run Full Contract Risk Audit", type="primary"):
        audit = analyze_full_contract(contract_input)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Overall Risk Score", f"{audit['overall_risk_score']} / 100")
        c2.metric("High Risk Clauses", audit["high_risk_count"])
        c3.metric("Medium Risk Clauses", audit["medium_risk_count"])
        c4.metric("Low Risk Clauses", audit["low_risk_count"])

        for idx, item in enumerate(audit["clauses"], 1):
            badge = "🔴" if item["predicted_risk"] == "High Risk" else ("🟠" if item["predicted_risk"] == "Medium Risk" else "🟢")
            with st.expander(f"{badge} Clause {idx}: {item['predicted_category']} — {item['predicted_risk']} ({item['risk_confidence']*100:.1f}% conf)", expanded=True):
                st.write(item["clause_text"])
                st.markdown(f"**Top Predictive Legal N-Grams:** `{', '.join(t['term'] for t in item['top_ngram_triggers'])}`")
                if item["detected_red_flags"]:
                    st.warning(f"Detected Risk Red Flags: {', '.join(item['detected_red_flags'])}")
                st.info(f"**Recommended Redline Action:** {item['redline_suggestion']}")

        st.download_button(
            "Download JSON Legal Audit Memo",
            data=json.dumps(audit, indent=2),
            file_name="clauselens_audit_report.json",
            mime="application/json",
        )

with tab2:
    st.subheader("Single Clause Deep Inspection")
    single_clause = st.text_input("Enter any legal clause:", value="Customer hereby irrevocably assigns to Vendor all worldwide right, title, and interest in Customer's pre-existing background IP.")
    if single_clause.strip():
        res = explain_clause(single_clause)
        col_a, col_b = st.columns(2)
        col_a.metric("Predicted Clause Category", res["predicted_category"], f"{res['category_confidence']*100:.1f}% confidence")
        col_b.metric("Risk Severity", res["predicted_risk"], f"{res['risk_confidence']*100:.1f}% confidence")
        st.info(f"**Redline Playbook Guidance:** {res['redline_suggestion']}")

    st.divider()
    st.subheader("Semantic Precedent Clause Search")
    search_q = st.text_input("Search corpus by legal concept:", value="limitation of liability capped at twelve months fees")
    if search_q.strip():
        hits = semantic_clause_search(search_q, top_k=5)
        st.dataframe(pd.DataFrame(hits)[["clause_id", "clause_category", "risk_level", "similarity_score", "clause_text"]], use_container_width=True)

with tab3:
    col1, col2 = st.columns(2)
    col1.image(str(OUTPUTS_DIR / "confusion_matrix.png"), caption="Clause Category Confusion Matrix")
    col2.image(str(OUTPUTS_DIR / "risk_distribution.png"), caption="Risk Severity Distribution by Clause Category")
    st.image(str(OUTPUTS_DIR / "top_predictive_terms.png"), caption="Top Predictive Word N-Grams per Legal Category")
