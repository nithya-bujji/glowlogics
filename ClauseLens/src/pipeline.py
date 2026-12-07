import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

SEED = 42
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

CLAUSE_CATEGORIES = [
    "Indemnification & Liability",
    "Confidentiality & NDA",
    "Termination & Renewal",
    "Intellectual Property & Licensing",
    "Payment & SLA Penalties",
    "Governing Law & Arbitration",
]

RISK_LEVELS = ["Low Risk", "Medium Risk", "High Risk"]

REDLINE_PLAYBOOK = {
    ("Indemnification & Liability", "High Risk"): "Replace uncapped unilateral liability with a mutual liability cap equal to 12 months of fees paid and exclude indirect or consequential damages.",
    ("Indemnification & Liability", "Medium Risk"): "Clarify that indemnification obligations are subject to prompt written notice, sole defense control, and the general liability cap.",
    ("Confidentiality & NDA", "High Risk"): "Make confidentiality obligations strictly mutual, limit survival to 3-5 years post-termination, and carve out independently developed or publicly available information.",
    ("Confidentiality & NDA", "Medium Risk"): "Add standard judicial subpoena notice provisions and limit permitted disclosures to employees and advisors under written confidentiality duties.",
    ("Termination & Renewal", "High Risk"): "Remove unilateral termination-for-convenience without refund and replace automatic 12-month auto-renewal with mutual written renewal or a 30-day opt-out window.",
    ("Termination & Renewal", "Medium Risk"): "Add a 30-day written cure period before any termination for material breach takes effect and require pro-rata refund of prepaid unused fees.",
    ("Intellectual Property & Licensing", "High Risk"): "Restrict IP assignment strictly to custom deliverables paid in full, preserving Vendor/Client pre-existing background IP and granting a non-exclusive license.",
    ("Intellectual Property & Licensing", "Medium Risk"): "Clarify that aggregated telemetry data must be strictly anonymized and cannot identify Customer or Customer confidential records.",
    ("Payment & SLA Penalties", "High Risk"): "Remove unilateral fee escalation without cap, extend payment terms from Net-7 to Net-30, and include binding SLA service credits for downtime below 99.9%.",
    ("Payment & SLA Penalties", "Medium Risk"): "Cap late payment interest at 1.0% per month (or statutory maximum) and require 15 days written notice before service suspension.",
    ("Governing Law & Arbitration", "High Risk"): "Change exclusive foreign venue and one-sided fee-shifting to neutral jurisdiction with standard ICC/AAA rules and each party bearing its own legal fees.",
    ("Governing Law & Arbitration", "Medium Risk"): "Add a 15-day executive escalation and good-faith mediation step prior to formal arbitration filing.",
}


def generate_synthetic_contracts(n_samples: int = 1260, seed: int = SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    templates = {
        "Indemnification & Liability": {
            "High Risk": [
                "Vendor shall have zero liability for any data breach, gross negligence, or willful misconduct, whereas Customer shall indemnify Vendor on an uncapped basis for all third-party claims.",
                "In no event shall Provider's aggregate liability exceed one hundred dollars ($100), while Client assumes unlimited indemnification liability for all indirect and consequential damages.",
                "Client agrees to defend, indemnify, and hold harmless Provider from any and all claims, penalties, and regulatory fines without monetary cap or limitation of liability.",
            ],
            "Medium Risk": [
                "Each party shall indemnify the other against third-party intellectual property infringement claims, provided that aggregate liability under this Agreement is capped at two times annual fees.",
                "Provider's total cumulative liability arising out of this Agreement shall not exceed fees paid in the preceding six months, excluding breaches of confidentiality.",
                "Indemnifying party shall control the defense of any covered claim, subject to indemnified party's prior written consent for any non-monetary settlement.",
            ],
            "Low Risk": [
                "Neither party shall be liable for indirect, incidental, special, or consequential damages, and each party's aggregate liability is mutually capped at twelve months of fees paid.",
                "Each party mutually agrees to indemnify, defend, and hold harmless the other from bodily injury, tangible property damage, or third-party IP infringement caused by its breach.",
                "Subject to prompt written notice and reasonable cooperation, each party provides reciprocal indemnification capped at 100% of total contract value.",
            ],
        },
        "Confidentiality & NDA": {
            "High Risk": [
                "All information disclosed by Provider is deemed perpetual trade secrets forever, while Provider may freely share Customer data and feedback with third-party marketers without restriction.",
                "Recipient shall maintain strict confidentiality in perpetuity without exception, waiving any carve-out for independently developed information or court-ordered disclosures.",
                "Disclosing Party makes no obligation to protect Recipient's proprietary materials and may publish Recipient's internal metrics and architecture in public case studies.",
            ],
            "Medium Risk": [
                "Confidential Information shall remain protected for seven years following expiration, and Recipient must notify Disclosing Party within 24 hours of any subpoena.",
                "Recipient may disclose Confidential Information solely to full-time employees on a strict need-to-know basis, remaining strictly liable for any unauthorized subcontractor access.",
                "All oral disclosures must be summarized in writing within ten business days to qualify for confidential treatment under this non-disclosure section.",
            ],
            "Low Risk": [
                "Both parties mutually agree to protect Confidential Information using reasonable care for three years post-termination, excluding public, prior-known, or independently developed data.",
                "If compelled by law or court order to disclose Confidential Information, Receiving Party shall provide prompt prior notice to allow Disclosing Party to seek a protective order.",
                "Upon written request or termination, Receiving Party shall promptly return or certify destruction of all tangible Confidential Information within fifteen business days.",
            ],
        },
        "Termination & Renewal": {
            "High Risk": [
                "This Agreement automatically renews for successive twenty-four month terms unless Customer gives written notice at least 180 days prior, with zero refund upon early cancellation.",
                "Provider may terminate this Agreement for convenience at any time upon 24 hours notice and retain all prepaid annual subscription fees without pro-rata reimbursement.",
                "Any single delayed invoice entitles Provider to immediately terminate the contract permanently and accelerate 100% of remaining multi-year contract fees.",
            ],
            "Medium Risk": [
                "Either party may terminate for material breach if such breach remains uncured fifteen days after written notice; prepaid fees are non-refundable unless Provider breached.",
                "The initial twelve-month term shall automatically renew for one-year periods unless either party delivers written non-renewal notice at least 60 days before expiration.",
                "Customer may terminate for convenience upon 90 days written notice subject to an early termination fee equal to twenty-five percent of remaining contract value.",
            ],
            "Low Risk": [
                "Either party may terminate this Agreement for cause upon thirty days written notice if the other party fails to cure a material breach within such cure period.",
                "Upon termination by Customer for Provider's uncured breach, Provider shall refund all prepaid, unused fees on a pro-rata basis within thirty days.",
                "This Agreement shall not automatically renew without mutual written consent executed at least thirty days prior to the end of the current subscription term.",
            ],
        },
        "Intellectual Property & Licensing": {
            "High Risk": [
                "Customer hereby irrevocably assigns to Vendor all worldwide right, title, and interest in Customer's pre-existing background IP, datasets, and derivative workflows created during onboarding.",
                "Vendor retains perpetual, royalty-free, irrevocable ownership over all custom software and proprietary models built exclusively for Client under this Statement of Work.",
                "Any suggestions, bug reports, or operational metrics generated by Customer become the sole intellectual property of Provider with unrestricted commercial resale rights.",
            ],
            "Medium Risk": [
                "Provider grants Customer a non-exclusive, non-transferable license to use the platform internally during the term, and Provider may use de-identified telemetry to train models.",
                "Custom deliverables are licensed perpetually to Customer upon full payment, while Provider retains ownership of underlying generic frameworks and reusable libraries.",
                "Customer shall not reverse engineer, decompile, or create derivative works from the licensed software except to the extent expressly permitted by applicable statutory law.",
            ],
            "Low Risk": [
                "Each party retains sole and exclusive ownership of all pre-existing intellectual property, and upon full payment, Vendor assigns all custom deliverables exclusively to Client.",
                "Vendor grants Client a worldwide, non-exclusive, fully paid-up license to use all embedded Vendor background tools necessary to operate the delivered software.",
                "Vendor warrants that the software and deliverables do not infringe any third-party patent, copyright, or trade secret under applicable intellectual property laws.",
            ],
        },
        "Payment & SLA Penalties": {
            "High Risk": [
                "All invoices are due within five days of receipt; overdue balances accrue 5% monthly compound interest, and Provider disclaims all uptime guarantees or SLA service credits.",
                "Provider may increase subscription pricing by up to 35% at any time upon ten days notice, and all fees are non-cancelable and non-refundable under any circumstance.",
                "Disputed invoice amounts must still be paid in full immediately, and Provider may suspend mission-critical production access without prior notice for minor billing delays.",
            ],
            "Medium Risk": [
                "Invoices are payable Net-15 from invoice date; undisputed late payments accrue interest at 1.5% per month, and annual renewal increases shall not exceed 7%.",
                "Provider targets 99.5% monthly uptime availability, offering a 5% service credit capped at one month's fee as Customer's sole and exclusive remedy for downtime.",
                "Customer must notify Provider in writing of any billing discrepancy within fifteen days of invoice receipt or the invoice shall be deemed conclusively accepted.",
            ],
            "Low Risk": [
                "Undisputed invoices shall be paid within thirty days (Net-30) of receipt; Customer may withhold disputed amounts in good faith while parties resolve the discrepancy.",
                "Provider guarantees 99.9% monthly service availability and shall issue tiered SLA service credits up to 25% of monthly fees for verified downtime incidents.",
                "Subscription fees remain fixed for the entire initial term, and any subsequent renewal price adjustment requires 60 days advance notice and is capped at 3%.",
            ],
        },
        "Governing Law & Arbitration": {
            "High Risk": [
                "This Agreement is governed exclusively by the laws of an offshore jurisdiction selected solely by Vendor, and Customer waives all rights to discovery and must pay Vendor's legal fees regardless of outcome.",
                "Any dispute shall be resolved exclusively by a single arbitrator appointed solely by Provider in Provider's home city, with Customer bearing 100% of arbitration filing costs.",
                "Customer irrevocably waives any right to seek injunctive relief or judicial review while Provider retains unilateral access to courts in any jurisdiction worldwide.",
            ],
            "Medium Risk": [
                "This Agreement shall be governed by the laws of the State of Delaware, and disputes exceeding $100,000 shall be settled by binding AAA arbitration in Wilmington.",
                "The prevailing party in any formal litigation or arbitration proceeding shall be entitled to recover reasonable attorneys' fees and documented court costs.",
                "Before initiating arbitration, the parties shall attempt informal resolution for ten days, after which either party may file a demand under JAMS commercial rules.",
            ],
            "Low Risk": [
                "This Agreement is governed by the laws of the State of New York without regard to conflict-of-law principles, and disputes shall be resolved via neutral AAA arbitration.",
                "Prior to commencing arbitration, senior executives of both parties shall meet in good faith for thirty days to negotiate an amicable settlement of any dispute.",
                "Each party shall bear its own attorneys' fees and share neutral arbitrator administrative expenses equally unless otherwise awarded for bad-faith conduct.",
            ],
        },
    }

    contract_types = ["Enterprise SaaS MSA", "Mutual NDA", "Software License Agreement", "Vendor Procurement Contract", "Cloud Services SOW"]
    modifiers_prefix = [
        "Section 4.2: ",
        "Clause 7.1 — ",
        "Notwithstanding anything to the contrary herein, ",
        "For the avoidance of doubt, ",
        "Subject to the terms of this Schedule, ",
        "",
    ]
    modifiers_suffix = [
        " This obligation shall survive expiration or termination of the Agreement.",
        " Written notice must be delivered via certified courier or confirmed electronic mail.",
        " Compliance with this provision is a material condition of this contract.",
        " Reference ID: CL-2026.",
        "",
    ]

    rows = []
    per_bucket = max(1, n_samples // (len(CLAUSE_CATEGORIES) * len(RISK_LEVELS)))
    idx = 1
    for cat in CLAUSE_CATEGORIES:
        for risk in RISK_LEVELS:
            pool = templates[cat][risk]
            for i in range(per_bucket):
                base_text = pool[i % len(pool)]
                text = f"{rng.choice(modifiers_prefix)}{base_text}{rng.choice(modifiers_suffix)}".strip()
                rows.append({
                    "clause_id": f"CLS-{idx:04d}",
                    "contract_id": f"CTR-{(idx % 85) + 100:03d}",
                    "contract_type": rng.choice(contract_types),
                    "clause_text": text,
                    "clause_category": cat,
                    "risk_level": risk,
                })
                idx += 1

    rng.shuffle(rows)
    df = pd.DataFrame(rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_DIR / "contracts_dataset.csv", index=False)
    return df


def build_vectorizer() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, max_features=6000, stop_words="english")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=6000)),
    ])


def train_and_evaluate(seed: int = SEED) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_contracts(n_samples=1260, seed=seed)
    X_train, X_test, y_cat_train, y_cat_test, y_risk_train, y_risk_test = train_test_split(
        df["clause_text"],
        df["clause_category"],
        df["risk_level"],
        test_size=0.2,
        random_state=seed,
        stratify=df["clause_category"] + "__" + df["risk_level"],
    )

    cat_vec = build_vectorizer()
    X_tr_cat = cat_vec.fit_transform(X_train)
    X_te_cat = cat_vec.transform(X_test)

    cat_base = LogisticRegression(C=3.0, max_iter=1000, random_state=seed)
    cat_clf = CalibratedClassifierCV(cat_base, cv=3)
    cat_clf.fit(X_tr_cat, y_cat_train)

    y_cat_pred = cat_clf.predict(X_te_cat)
    y_cat_prob = cat_clf.predict_proba(X_te_cat)
    cat_acc = float(accuracy_score(y_cat_test, y_cat_pred))
    cat_f1 = float(f1_score(y_cat_test, y_cat_pred, average="macro"))
    cat_auc = float(roc_auc_score(y_cat_test, y_cat_prob, multi_class="ovr"))

    risk_vec = build_vectorizer()
    X_tr_risk = risk_vec.fit_transform(X_train)
    X_te_risk = risk_vec.transform(X_test)

    risk_base = LogisticRegression(C=3.0, max_iter=1000, random_state=seed)
    risk_clf = CalibratedClassifierCV(risk_base, cv=3)
    risk_clf.fit(X_tr_risk, y_risk_train)

    y_risk_pred = risk_clf.predict(X_te_risk)
    y_risk_prob = risk_clf.predict_proba(X_te_risk)
    risk_acc = float(accuracy_score(y_risk_test, y_risk_pred))
    risk_f1 = float(f1_score(y_risk_test, y_risk_pred, average="macro"))
    risk_auc = float(roc_auc_score(y_risk_test, y_risk_prob, multi_class="ovr"))

    cat_interp = LogisticRegression(C=3.0, max_iter=1000, random_state=seed).fit(X_tr_cat, y_cat_train)
    risk_interp = LogisticRegression(C=3.0, max_iter=1000, random_state=seed).fit(X_tr_risk, y_risk_train)

    joblib.dump({"vectorizer": cat_vec, "classifier": cat_clf, "interpretable": cat_interp}, MODELS_DIR / "clause_classifier.joblib")
    joblib.dump({"vectorizer": risk_vec, "classifier": risk_clf, "interpretable": risk_interp}, MODELS_DIR / "risk_scorer.joblib")

    search_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    corpus_matrix = search_vec.fit_transform(df["clause_text"])
    joblib.dump({
        "vectorizer": search_vec,
        "matrix": corpus_matrix,
        "records": df.to_dict(orient="records"),
    }, MODELS_DIR / "tfidf_search_index.joblib")

    eda = {
        "total_clauses": int(len(df)),
        "unique_contracts": int(df["contract_id"].nunique()),
        "avg_clause_words": round(float(df["clause_text"].str.split().str.len().mean()), 2),
        "category_counts": df["clause_category"].value_counts().to_dict(),
        "risk_counts": df["risk_level"].value_counts().to_dict(),
    }
    (OUTPUTS_DIR / "eda_summary.json").write_text(json.dumps(eda, indent=2), encoding="utf-8")

    eval_results = {
        "category_accuracy": round(cat_acc, 4),
        "category_macro_f1": round(cat_f1, 4),
        "category_roc_auc": round(cat_auc, 4),
        "risk_accuracy": round(risk_acc, 4),
        "risk_macro_f1": round(risk_f1, 4),
        "risk_roc_auc": round(risk_auc, 4),
        "test_samples": int(len(X_test)),
        "category_report": classification_report(y_cat_test, y_cat_pred, output_dict=True),
        "risk_report": classification_report(y_risk_test, y_risk_pred, output_dict=True),
    }
    (OUTPUTS_DIR / "evaluation_results.json").write_text(json.dumps(eval_results, indent=2), encoding="utf-8")

    cm = confusion_matrix(y_cat_test, y_cat_pred, labels=CLAUSE_CATEGORIES)
    short_labels = ["Indemnity", "NDA", "Termination", "IP/License", "Payment/SLA", "Gov Law"]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=short_labels, yticklabels=short_labels, ax=ax)
    ax.set_title("ClauseLens — Clause Category Confusion Matrix", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("True Category")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    ct = pd.crosstab(df["clause_category"], df["risk_level"])[RISK_LEVELS]
    fig, ax = plt.subplots(figsize=(9, 5))
    ct.plot(kind="bar", stacked=True, color=["#2ecc71", "#f39c12", "#e74c3c"], ax=ax)
    ax.set_title("ClauseLens — Clause Category vs. Risk Severity Distribution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Clause Category")
    ax.set_ylabel("Number of Clauses")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "risk_distribution.png", dpi=150)
    plt.close(fig)

    word_vec = cat_vec.transformer_list[0][1]
    word_names = word_vec.get_feature_names_out()
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for idx_c, cls_name in enumerate(cat_interp.classes_):
        ax = axes[idx_c // 3, idx_c % 3]
        coefs = cat_interp.coef_[idx_c][: len(word_names)]
        top_idx = np.argsort(coefs)[-6:]
        ax.barh([word_names[i] for i in top_idx], coefs[top_idx], color="#3b82f6")
        ax.set_title(cls_name.split("&")[0].strip(), fontsize=10, fontweight="bold")
    plt.suptitle("ClauseLens — Top Predictive Legal N-Grams by Category", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "top_predictive_terms.png", dpi=150)
    plt.close(fig)

    return eval_results
