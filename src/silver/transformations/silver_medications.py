# Silver: cleaned, corrected, deduplicated medications + quarantine
import dlt
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# ---- Quality rules: name -> condition a GOOD row must satisfy -------------------------
# coalesce(..., false): if a rule evaluates to NULL (missing data), treat it as a FAIL
RULES = {
    "patient_present":       "coalesce(patient_id IS NOT NULL, false)",
    "drug_code_present":     "coalesce(drug_code IS NOT NULL, false)",
    "start_present":         "coalesce(start_ts IS NOT NULL, false)",
    "stop_not_before_start": "coalesce(stop_ts IS NULL OR stop_ts >= start_ts, false)",
    "dispenses_valid":       "coalesce(dispenses >= 0, false)",
}
ALL_RULES_PASS = " AND ".join(f"({rule})" for rule in RULES.values())  # one combined condition


# ---- Step 1: typed + corrected + deduplicated (temporary view, not saved as a table) ----
@dlt.view(comment="Typed, STOP-corrected, deduplicated medications before quality rules.")
def medications_prepared():
    df = (
        spark.read.table("adhereiq.bronze.medications")
        .select(
            F.col("PATIENT").alias("patient_id"),
            F.col("ENCOUNTER").alias("encounter_id"),
            F.col("PAYER").alias("payer_id"),
            F.col("CODE").alias("drug_code"),                                  # RxNorm code
            F.col("DESCRIPTION").alias("drug_name"),
            F.expr("try_cast(START AS TIMESTAMP)").alias("start_ts"),         # NULL instead of error
            F.expr("try_cast(STOP AS TIMESTAMP)").alias("stop_ts_raw"),
            F.expr("try_cast(DISPENSES AS INT)").alias("dispenses"),
            F.expr("try_cast(BASE_COST AS DECIMAL(12,2))").alias("base_cost"),
            F.expr("try_cast(PAYER_COVERAGE AS DECIMAL(12,2))").alias("payer_coverage"),
            F.expr("try_cast(TOTALCOST AS DECIMAL(12,2))").alias("total_cost"),
            F.col("REASONCODE").alias("reason_code"),                         # SNOMED code
            F.col("REASONDESCRIPTION").alias("reason_description"),
            F.col("_source_file"),
            F.col("_ingested_at"),
        )
    )

    # Correction rule: STOP up to 7 days before START = Synthea weekly-timestep artifact -> set STOP = START
    small_backwards = (
        (F.col("stop_ts_raw") < F.col("start_ts"))
        & (F.col("stop_ts_raw") >= F.col("start_ts") - F.expr("INTERVAL 7 DAYS"))
    )
    df = (
        df.withColumn("stop_corrected", F.coalesce(small_backwards, F.lit(False)))   # flag what we fixed
          .withColumn("stop_ts", F.when(F.col("stop_corrected"), F.col("start_ts"))
                                  .otherwise(F.col("stop_ts_raw")))
          .drop("stop_ts_raw")
    )

    # Dedup rule: per (patient, encounter, drug, start) keep the row with the LATEST stop
    # (NULL stop = still ongoing = latest), which removes the zero-length stub rows
    w = Window.partitionBy("patient_id", "encounter_id", "drug_code", "start_ts") \
              .orderBy(F.col("stop_ts").desc_nulls_first(), F.col("dispenses").desc())
    return (
        df.withColumn("_rn", F.row_number().over(w))
          .filter("_rn = 1")
          .drop("_rn")
    )


# ---- Step 2: clean Silver table (rows failing any rule are dropped and counted) ----------
@dlt.table(name="medications", comment="Clean Silver medications.")
@dlt.expect_all_or_drop(RULES)
def medications():
    return spark.read.table("medications_prepared")


# ---- Step 3: quarantine table (rows failing any rule, with the names of the rules they failed)
@dlt.table(name="medications_quarantine", comment="Medication rows that failed Silver quality rules.")
def medications_quarantine():
    failed = F.filter(                                                     # keep only non-null entries
        F.array(*[F.when(~F.expr(cond), F.lit(name)) for name, cond in RULES.items()]),
        lambda x: x.isNotNull(),
    )
    return (
        spark.read.table("medications_prepared")
        .filter(f"NOT ({ALL_RULES_PASS})")                                 # only bad rows
        .withColumn("failed_rules", failed)                                # e.g. ["start_present"]
        .withColumn("_quarantined_at", F.current_timestamp())
    )