# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Batch scoring: GLP-1 discontinuation risk
# MAGIC Loads the **@champion** model from Unity Catalog, scores every patient in the feature table,
# MAGIC adds a risk tier and the top 3 SHAP risk factors, and writes `adhereiq.gold.patient_risk_scores`.

# COMMAND ----------

# MAGIC %pip install xgboost shap

# COMMAND ----------

dbutils.library.restartPython()   # reload Python so the new libraries are importable

# COMMAND ----------

import mlflow, numpy as np, pandas as pd, shap
from mlflow import MlflowClient
from pyspark.sql import functions as F

mlflow.set_registry_uri("databricks-uc")
MODEL_NAME = "adhereiq.ml.glp1_discontinuation_model"

model = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}@champion")             # always the approved version
version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version

FEATURES = [
    "age_at_index", "is_female", "income",
    "latest_hba1c", "days_since_last_hba1c", "latest_bmi", "latest_systolic_bp",
    "n_visits_365d", "n_er_visits_365d",
    "n_active_conditions", "has_social_isolation",
    "n_active_meds", "on_insulin", "years_with_diabetes",
]

df = spark.table("adhereiq.gold.feat_patient_baseline").toPandas()   # features only, no label
df[FEATURES] = df[FEATURES].astype("float64")
print(f"Scoring {len(df)} patients with model version {version}")

# COMMAND ----------

df["risk_score"] = model.predict_proba(df[FEATURES])[:, 1]          # probability of stopping

# Risk tier by rank: top 20% = High (matches outreach capacity), next 30% = Medium, rest = Low
pct = df["risk_score"].rank(pct=True)
df["risk_tier"] = np.where(pct > 0.80, "High", np.where(pct > 0.50, "Medium", "Low"))

# Top 3 features pushing THIS patient's risk UP (SHAP)
sv = shap.TreeExplainer(model)(df[FEATURES]).values
def top_reasons(row):
    idx = [i for i in np.argsort(-row) if row[i] > 0][:3]           # biggest positive pushes
    return ", ".join(FEATURES[i] for i in idx)
df["top_risk_factors"] = [top_reasons(r) for r in sv]

out = df[["episode_id", "patient_id", "index_date", "risk_score", "risk_tier", "top_risk_factors"]].copy()
out["model_version"] = str(version)

(spark.createDataFrame(out)
      .withColumn("scored_at", F.current_timestamp())
      .write.mode("overwrite")
      .option("overwriteSchema", "true")
      .saveAsTable("adhereiq.gold.patient_risk_scores"))

# COMMAND ----------

display(spark.sql("""
    SELECT risk_tier, COUNT(*) AS patients, ROUND(AVG(risk_score), 3) AS avg_risk
    FROM adhereiq.gold.patient_risk_scores
    GROUP BY risk_tier
    ORDER BY avg_risk DESC"""))
