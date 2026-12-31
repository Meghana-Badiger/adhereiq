<div align="center">

# AdhereIQ

**Therapy-adherence intelligence for GLP-1 (semaglutide / Ozempic) patients: a governed lakehouse, an explainable discontinuation-risk model, and an AI assistant that answers questions about the cohort in plain English.**

[![CI](https://github.com/Meghana-Badiger/adhereiq/actions/workflows/ci.yml/badge.svg)](https://github.com/Meghana-Badiger/adhereiq/actions/workflows/ci.yml)
[![Live app](https://img.shields.io/badge/live%20app-adhereiq.streamlit.app-FFA41B?logo=streamlit&logoColor=white)](https://adhereiq.streamlit.app/)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Databricks](https://img.shields.io/badge/Databricks-Free%20Edition-FF3621?logo=databricks&logoColor=white)
![dbt](https://img.shields.io/badge/dbt-1.12-FF694B?logo=dbt&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)

### [▶ Try the live app](https://adhereiq.streamlit.app/)

<img src="docs/images/ai_home.png" alt="AdhereIQ AI assistant landing page" width="900">

</div>

> All data is **synthetic** (generated with [Synthea](https://github.com/synthetichealth/synthea)). Nothing here describes real people, and nothing here is medical advice.

---

## The problem

GLP-1 drugs such as semaglutide only work if patients keep taking them, yet many stop within the first year, often during the first weeks while the dose is being increased. For a pharma company, every patient who stops is lost benefit for the patient and lost revenue for the brand. Real-world-evidence (RWE) teams therefore need to answer three questions:

| Question | AdhereIQ answer |
|---|---|
| **Who keeps taking the medicine?** | Adherence (PDC) and persistence analytics built from pharmacy fills |
| **Who is likely to stop, and why?** | An XGBoost model scores every patient at therapy start; SHAP explains each score |
| **Can a non-technical user explore it?** | An AI assistant turns plain-English questions into safe, checked SQL and shows its reasoning |

## Highlights

| | Result |
|---|---|
| **Cohort** | 1,170 synthetic type 2 diabetes patients starting semaglutide, followed for 365 days |
| **Adherence** | 76% adherent (PDC ≥ 0.8), average PDC 0.80; 25% stopped within a year, **64% of stops in the first 60 days** |
| **Risk model** | XGBoost, time-based validation: ROC-AUC **0.653**, PR-AUC **0.405**, top-10% precision **55%** (≈ 2.2× the base rate) |
| **Risk tiers** | High-risk patients stopped **3.8×** as often as low-risk patients (51% vs 14%) |
| **AI assistant** | **100% execution accuracy** on a 22-question gold set (counts, rates, synonyms, comparisons, refusals, unsafe requests) |
| **Quality gates** | 59 dbt data tests, 48 pytest tests, lint and dbt compile checks on every push |
| **Cost** | ₹0: free tiers only (Databricks Free Edition, Gemini API free tier, Streamlit Community Cloud, GitHub Actions) |

---

## Architecture

```mermaid
flowchart LR
    subgraph SRC["Source"]
        S["Synthea<br/>+ custom GLP-1 module"]
    end
    subgraph DBX["Databricks Free Edition · Unity Catalog"]
        B["Bronze<br/>Auto Loader<br/>CSV + FHIR"]
        SV["Silver<br/>Lakeflow pipeline<br/>quality rules + quarantine"]
        G["Gold<br/>dbt: episodes, PDC,<br/>persistence, features,<br/>OMOP CDM"]
        M["ML<br/>XGBoost + MLflow<br/>UC registry · SHAP<br/>batch scoring"]
    end
    subgraph APP["Streamlit Community Cloud"]
        P[("Parquet<br/>snapshot")]
        A["App<br/>DuckDB · Gemini<br/>text-to-SQL · narratives"]
    end
    S --> B --> SV --> G --> M
    G --> P
    M --> P --> A
```

* **One Databricks job, defined as code** (Asset Bundles): `bronze_csv` + `bronze_fhir` → `silver` → `gold_dbt` (`dbt build`) → `ml_score`, with retries, timeout, failure e-mail and a daily schedule.
* **The public app never touches the workspace.** Gold is exported to a single read-only Parquet snapshot that the app queries with DuckDB.

---

## 1 · Data engineering

| Layer | What happens | Tech |
|---|---|---|
| **Source** | Synthetic EHR + claims-style data for 2,500 diabetic patients (fixed seed). A custom Synthea module simulates GLP-1 eligibility, 8-week dose titration, maintenance and realistic stop risks (age, income, BMI, HbA1c, insulin, social isolation). | Synthea (Java), GMF JSON module |
| **Bronze** | Incremental, idempotent ingestion of CSV and FHIR bundles: schema inference stored, rescued-data column, schema evolution, checkpoints. | Auto Loader (`cloudFiles`, `availableNow`) |
| **Silver** | Typing, de-duplication and data-quality **expectations**; bad rows are dropped or **quarantined** with the failed rule recorded. Clinical plausibility rules (e.g. HbA1c 4–20 %). | Lakeflow Declarative Pipelines |
| **Gold** | Staging → intermediate → marts. Therapy **episodes** (gaps-and-islands with a 30-day grace period), **PDC** on a calendar-day spine, **persistence with censoring** (death / data cut-off), point-in-time **ML features**, and **OMOP CDM** tables (`person`, `drug_exposure`, `drug_era`, …). | dbt Core + dbt-databricks (18 models, 59 tests) |

**Data-quality story.** Profiling showed that **42% of HbA1c lab results (29,999 of 72,116) were below 4%**, which is physiologically impossible. It was a simulator artefact, and the model had learned it as a top driver. The fix: a plausibility rule in Silver (Bronze keeps the originals for audit), a dbt test that blocks impossible values from reaching Gold, then retraining. Missing HbA1c turned out to be a real signal (44% of those patients stopped vs 25% overall), an example of *informative missingness*.

## 2 · Machine learning

<img src="docs/images/persistence.png" alt="Kaplan-Meier persistence curves by risk tier" width="820">

* **Target:** discontinuation within 365 days, only for patients with a full year of follow-up (no censoring bias; enforced by a dbt test).
* **Features:** 14 facts known **before** therapy start (age, income, labs, visits, medications, conditions…). A dbt test fails the build if any feature date is on or after the index date (no leakage).
* **Validation:** time-based split (train on earlier starters, test on later ones), logistic-regression baseline, then XGBoost; calibration checked with the Brier score and a predicted-vs-actual table by risk quintile; precision@k for a care-team "call list".
* **MLOps:** every run tracked in MLflow, the chosen model registered in Unity Catalog with a `@champion` alias, batch scoring writes `gold.patient_risk_scores` with each patient's **top 3 SHAP drivers**.

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Logistic regression (baseline) | 0.621 | 0.311 | 0.263 |
| **XGBoost (chosen)** | **0.653** | **0.405** | **0.178** |

<img src="docs/images/risk_card.png" alt="Patient risk card with SHAP drivers" width="820">

## 3 · AI assistant (text-to-SQL with guardrails)

<img src="docs/images/ai_answer.png" alt="AI assistant answering a question with a chart" width="820">

Every question goes through the same transparent pipeline, and the app shows each step live:

| Step | What happens |
|---|---|
| **Understand (RAG)** | Hybrid retrieval over a data dictionary: keyword match on column names and synonyms + Gemini embeddings (cosine similarity). |
| **Write SQL** | Gemini drafts one DuckDB query from a grounded, few-shot prompt. |
| **Safety check** | The SQL is parsed into a syntax tree (sqlglot) and allow-listed: a single read-only `SELECT`, only the `patients` table, only real columns, no file/network functions, row limit enforced. Rejected SQL gets one **self-correction** attempt. |
| **Run** | DuckDB in memory with external access disabled and the configuration locked. |
| **Answer** | Plain-English headline, auto chart, table, the exact SQL, and a "How I answered" trace with retrieval scores and per-step latency. |

<img src="docs/images/ai_trace.png" alt="Reasoning trace with retrieved columns and similarity scores" width="820">

* **Evaluation:** a 22-question gold set across 11 categories, scored by **execution accuracy** (results compared, not SQL text): **100%**.
* **Risk narratives:** Gemini rewrites only one patient's facts; code rejects any number not in the facts and any medical-advice wording, appends a disclaimer, and falls back to a rule-based template.
* **Free-tier resilience:** fallback across several Gemini/Gemma models on quota errors, a shared answer cache, and a per-session question limit.

## 4 · DevOps

* **Databricks Asset Bundles:** the pipeline and job are version-controlled and deployed with `databricks bundle deploy`.
* **GitHub Actions CI:** `ruff` lint, 48 `pytest` tests (guardrails, text-to-SQL flow with a fake LLM, narratives, scorer, and a smoke test of every app page) and `dbt parse`, with no secrets needed.
* **Continuous deployment:** Streamlit Community Cloud redeploys the app on every push to `main`; the API key lives in the platform's secrets store.

---

## Tech stack

| Area | Tools |
|---|---|
| Data generation | Synthea, custom GLP-1 module (FHIR R4 + CSV) |
| Lakehouse | Databricks Free Edition, Unity Catalog, Delta Lake, Auto Loader, Lakeflow Declarative Pipelines |
| Transformation | dbt Core, dbt-databricks, OMOP CDM |
| ML | scikit-learn, XGBoost, SHAP, MLflow, Unity Catalog model registry |
| AI | Google Gemini API (generation + embeddings), sqlglot, DuckDB |
| App | Streamlit, Altair, pandas, PyArrow |
| DevOps | Databricks Asset Bundles, GitHub Actions, ruff, pytest |

## Repository map

```
adhereiq/
├── synthea/modules/glp1_therapy.json   # custom Synthea module (titration, stop risks)
├── scripts/generate_synthea.ps1        # reproducible data generation
├── src/
│   ├── bronze/                         # Auto Loader ingestion notebooks (CSV, FHIR)
│   ├── silver/transformations/         # Lakeflow pipeline: expectations + quarantine
│   ├── ml/                             # training notebook + batch scoring
│   └── app_export/                     # Gold -> Parquet snapshot for the app
├── adhereiq_dbt/                       # Gold layer: staging, intermediate, marts, OMOP, tests
├── resources/                          # Asset Bundle job + pipeline definitions
├── databricks.yml                      # bundle configuration
├── app/
│   ├── streamlit_app.py                # app entry point
│   ├── views/                          # AI assistant, overview, risk explorer, about
│   ├── ai/                             # guardrails, text-to-SQL, narratives, evaluation
│   ├── data/patient_cohort.parquet     # read-only snapshot (synthetic)
│   └── tests/                          # pytest suite
└── .github/workflows/ci.yml            # CI pipeline
```

## Run it locally

```bash
git clone https://github.com/Meghana-Badiger/adhereiq.git
cd adhereiq
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r app/requirements.txt
cp .env.example .env                                    # add a free Gemini API key (optional)
streamlit run app/streamlit_app.py
python -m pytest -q                                     # 48 tests, no API key needed
```

Without a Gemini key, the overview, risk explorer and rule-based explanations still work; only the AI features are switched off.

**Full pipeline (optional).** Generate data with `scripts/generate_synthea.ps1`, upload it to the `adhereiq.raw.landing` volume, then:

```bash
databricks bundle deploy
databricks bundle run adhereiq_end_to_end
```

## Limitations

* Small, synthetic cohort: patterns come from the simulation, so results are illustrative, not clinical findings.
* The model is good at **ranking** patients, not at certainty about one person; some drivers (e.g. blood pressure) are likely chance patterns.
* Associations, not causes. AdhereIQ is not a medical device and gives no medical advice.

## License

[MIT](LICENSE) © Meghana Badiger
