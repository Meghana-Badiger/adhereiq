# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Export app snapshot
# MAGIC Builds ONE wide, read-only cohort table from Gold (features + PDC + persistence + ML risk)
# MAGIC and writes it as Parquet to a Unity Catalog volume. The Streamlit app / AI cohort builder
# MAGIC query this file locally with DuckDB, so the public app never touches the workspace.

# COMMAND ----------

spark.sql("CREATE VOLUME IF NOT EXISTS adhereiq.gold.exports")       # files exported for the app
EXPORT_PATH = "/Volumes/adhereiq/gold/exports/patient_cohort.parquet"

# COMMAND ----------

cohort = spark.sql("""
    SELECT
        f.patient_id,
        f.index_date                                   AS therapy_start_date,
        CAST(f.age_at_index AS INT)                    AS age,
        CASE WHEN f.is_female = 1 THEN 'F' ELSE 'M' END AS gender,
        CAST(f.income AS INT)                          AS income,
        ROUND(f.latest_hba1c, 1)                       AS hba1c,
        ROUND(f.latest_bmi, 1)                         AS bmi,
        ROUND(f.latest_systolic_bp, 0)                 AS systolic_bp,
        CAST(f.n_active_meds AS INT)                   AS other_medications,
        CAST(f.on_insulin AS INT)                      AS on_insulin,
        CAST(f.has_social_isolation AS INT)            AS socially_isolated,
        CAST(f.n_visits_365d AS INT)                   AS visits_last_year,
        CAST(f.n_er_visits_365d AS INT)                AS er_visits_last_year,
        ROUND(pdc.pdc, 3)                              AS pdc,
        pdc.is_adherent,
        per.outcome_365,
        per.persistence_days,
        ROUND(r.risk_score, 3)                         AS risk_score,
        r.risk_tier,
        r.top_risk_factors,
        r.model_version
    FROM adhereiq.gold.feat_patient_baseline     f
    LEFT JOIN adhereiq.gold.mart_patient_pdc         pdc ON pdc.episode_id = f.episode_id
    LEFT JOIN adhereiq.gold.mart_patient_persistence per ON per.episode_id = f.episode_id
    LEFT JOIN adhereiq.gold.patient_risk_scores      r   ON r.episode_id   = f.episode_id
""")

pdf = cohort.toPandas()  
pdf.attrs = {}                            # ~1,200 rows: small enough for one file
pdf.to_parquet(EXPORT_PATH, index=False)          # write straight into the UC volume
print(f"Exported {len(pdf)} rows, {len(pdf.columns)} columns -> {EXPORT_PATH}")
display(cohort.limit(5))
