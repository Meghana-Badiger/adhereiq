"""About & model card: how the platform is built, how well it works, and its limits."""
import html

import streamlit as st

from core import REPO_URL, hero, kpi_cards, load_cohort, section

df = load_cohort()

hero("about · end-to-end portfolio project",
     "An end-to-end real-world-evidence platform, built on free tools",
     "From simulated patient records to a governed lakehouse, an explainable ML model and a guarded "
     "AI assistant. All data is synthetic; nothing here is medical advice.",
     ["Databricks Free Edition", "Unity Catalog", "Lakeflow", "dbt", "MLflow", "Gemini", "Streamlit"])

b1, b2, _ = st.columns([1.3, 1.1, 3])
b1.link_button("View the source code", REPO_URL, icon=":material/code:", type="primary", width="stretch")
b2.page_link("views/cohort_builder.py", label="Try the AI assistant", icon=":material/auto_awesome:")

section("How the data flows", "Medallion architecture, orchestrated as one Databricks job.", "pipeline")
steps = [
    ("01", "Synthea", "Synthetic patients + a custom GLP-1 therapy module (titration, stop risks)."),
    ("02", "Bronze", "Auto Loader ingests CSV + FHIR files incrementally, with checkpoints."),
    ("03", "Silver", "Lakeflow pipeline: typing, de-duplication, quality rules, quarantine."),
    ("04", "Gold", "dbt: therapy episodes, PDC, persistence with censoring, ML features, OMOP CDM, data tests."),
    ("05", "ML", "XGBoost with time-based validation, MLflow tracking, UC registry, SHAP, batch scoring."),
    ("06", "App + AI", "Parquet snapshot + DuckDB; Gemini text-to-SQL and narratives with guardrails."),
]
st.html('<div class="steps">' + "".join(
    f'<div class="step"><div class="n {t.lower()}">step_{n}</div><div class="t">{html.escape(t)}</div>'
    f'<div class="d">{html.escape(d)}</div></div>' for n, t, d in steps) + "</div>")

section("Model card", eyebrow="model", subtitle="Discontinuation within 365 days · XGBoost v2 (@champion) · evaluated on later patients (time-based split).")
kpi_cards([
    {"icon": "📈", "label": "ROC-AUC", "value": "0.653", "note": "ranking quality (0.5 = random)", "accent": "var(--ok)"},
    {"icon": "🎯", "label": "PR-AUC", "value": "0.405", "note": "base rate ≈ 0.24", "accent": "var(--flow)"},
    {"icon": "🔝", "label": "Top-10% precision", "value": "55%", "note": "≈ 2.2× the base rate", "accent": "var(--alarm)"},
    {"icon": "⚖️", "label": "Brier score", "value": "0.178", "note": "probability error (lower = better)", "accent": "var(--warn)"},
    {"icon": "🤖", "label": "Text-to-SQL accuracy", "value": "100%", "note": "22-question gold set", "accent": "var(--marker)"},
])

c1, c2 = st.columns(2, gap="large")
with c1:
    with st.container(border=True):
        section("What makes it trustworthy")
        st.markdown(
            "- **No leakage:** features use only data from *before* therapy start (enforced by a dbt test).\n"
            "- **Honest labels:** patients without a full year of follow-up are excluded from training.\n"
            "- **Data quality:** 42% of raw HbA1c results were physiologically impossible (a simulator artefact); "
            "they are dropped in Silver and blocked in Gold.\n"
            "- **Explainable:** SHAP drivers stored with every score.\n"
            "- **Guarded AI:** SQL is parsed and allow-listed; narratives are fact-checked in code.")
with c2:
    with st.container(border=True):
        section("Limits")
        st.markdown(
            f"- Small synthetic cohort ({len(df):,} patients); results are illustrative.\n"
            "- Modest accuracy: good for **ranking** patients, not for certainty about one person.\n"
            "- Some drivers (e.g. blood pressure) are likely chance patterns.\n"
            "- Associations, not causes. Not a medical device; not medical advice.\n"
            "- Free AI tier: limited questions per visitor.")

with st.expander("Key terms", icon=":material/menu_book:"):
    st.markdown(
        "| Term | Meaning |\n|---|---|\n"
        "| **PDC** (Proportion of Days Covered) | Share of days in the first year the patient had medicine. ≥ 0.8 = adherent. |\n"
        "| **Persistence** | Days on therapy before a supply gap longer than the grace period (= discontinued). |\n"
        "| **Censoring** | Follow-up ended early (death or data cut-off): not counted as stopping. |\n"
        "| **SHAP** | Shows how much each fact pushed one patient's score up or down. |\n"
        "| **RAG** | Retrieval-augmented generation: give the AI only the relevant column descriptions. |")
