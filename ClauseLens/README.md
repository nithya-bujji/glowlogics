# ClauseLens — Explainable Legal & Contract Intelligence Assistant

Multi-task NLP contract analysis and risk auditing platform built with calibrated TF-IDF word/character n-gram models, token-level feature attribution, semantic precedent search, and an interactive Streamlit dashboard.

## Key Features
- **Multi-Task Legal NLP Classification**: Classifies contract clauses across 6 enterprise categories (`Indemnification & Liability`, `Confidentiality & NDA`, `Termination & Renewal`, `Intellectual Property & Licensing`, `Payment & SLA Penalties`, `Governing Law & Arbitration`) and 3 risk severity tiers (`Low Risk`, `Medium Risk`, `High Risk`).
- **Token-Level N-Gram Explainability**: Extracts exact linear log-odds n-gram triggers and detects high-risk red-flag phrases.
- **Automated Redline Playbook**: Generates concrete negotiation fallback language for Medium and High Risk clauses.
- **Semantic Clause Search & Full Contract Audit**: Parses multi-clause contracts, computes an overall 0–100 risk score, searches precedent clauses via cosine similarity, and exports JSON audit memos.
