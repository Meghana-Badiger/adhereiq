# Silver: encounters, conditions, observations (typed, deduplicated, quality-checked)
import dlt
from pyspark.sql import functions as F


# ---------------- ENCOUNTERS (doctor visits) ----------------
@dlt.table(name="encounters", comment="Clean Silver encounters (visits).")
@dlt.expect_or_drop("encounter_id_present", "encounter_id IS NOT NULL")
@dlt.expect_or_drop("patient_present", "patient_id IS NOT NULL")
@dlt.expect_or_drop("start_valid", "start_ts IS NOT NULL")
@dlt.expect("stop_not_before_start", "stop_ts IS NULL OR stop_ts >= start_ts")   # warn only
def encounters():
    return (
        spark.read.table("adhereiq.bronze.encounters")
        .select(
            F.col("Id").alias("encounter_id"),
            F.col("PATIENT").alias("patient_id"),
            F.col("ORGANIZATION").alias("organization_id"),
            F.col("PROVIDER").alias("provider_id"),
            F.col("PAYER").alias("payer_id"),
            F.col("ENCOUNTERCLASS").alias("encounter_class"),          # ambulatory, inpatient, ...
            F.col("CODE").alias("encounter_code"),                     # SNOMED
            F.col("DESCRIPTION").alias("encounter_description"),
            F.expr("try_cast(START AS TIMESTAMP)").alias("start_ts"),
            F.expr("try_cast(STOP AS TIMESTAMP)").alias("stop_ts"),
            F.expr("try_cast(TOTAL_CLAIM_COST AS DECIMAL(12,2))").alias("total_claim_cost"),
            F.col("REASONCODE").alias("reason_code"),
            F.col("REASONDESCRIPTION").alias("reason_description"),
            F.col("_source_file"),
            F.col("_ingested_at"),
        )
        .dropDuplicates(["encounter_id"])                              # encounter ID is unique
    )


# ---------------- CONDITIONS (diagnoses) ----------------
@dlt.table(name="conditions", comment="Clean Silver conditions (diagnoses).")
@dlt.expect_or_drop("patient_present", "patient_id IS NOT NULL")
@dlt.expect_or_drop("condition_code_present", "condition_code IS NOT NULL")
@dlt.expect_or_drop("start_valid", "start_date IS NOT NULL")
@dlt.expect("stop_not_before_start", "stop_date IS NULL OR stop_date >= start_date")  # warn only
def conditions():
    return (
        spark.read.table("adhereiq.bronze.conditions")
        .select(
            F.col("PATIENT").alias("patient_id"),
            F.col("ENCOUNTER").alias("encounter_id"),
            F.col("CODE").alias("condition_code"),                     # SNOMED
            F.col("DESCRIPTION").alias("condition_description"),
            F.expr("try_cast(START AS DATE)").alias("start_date"),     # conditions are dates, not timestamps
            F.expr("try_cast(STOP AS DATE)").alias("stop_date"),       # NULL = still active
            F.col("_source_file"),
            F.col("_ingested_at"),
        )
        .dropDuplicates(["patient_id", "encounter_id", "condition_code", "start_date"])
    )


# ---------------- OBSERVATIONS (labs & vitals) ----------------
@dlt.table(name="observations", comment="Clean Silver observations (labs, vitals, surveys).")
@dlt.expect_or_drop("patient_present", "patient_id IS NOT NULL")
@dlt.expect_or_drop("observation_code_present", "observation_code IS NOT NULL")
@dlt.expect_or_drop("observed_at_valid", "observed_ts IS NOT NULL")
@dlt.expect("numeric_value_parsed", "value_type <> 'numeric' OR value_numeric IS NOT NULL")  # warn only
# Clinical plausibility: drop lab/vital values that are physically impossible (simulator artefacts).
# HbA1c (4548-4) 4-20 %, BMI (39156-5) 10-80 kg/m2, systolic BP (8480-6) 60-260 mmHg.
# Bronze keeps the original rows; DLT metrics record how many rows each rule dropped.
@dlt.expect_or_drop("hba1c_plausible", "observation_code <> '4548-4' OR value_numeric BETWEEN 4 AND 20")
@dlt.expect_or_drop("bmi_plausible", "observation_code <> '39156-5' OR value_numeric BETWEEN 10 AND 80")
@dlt.expect_or_drop("systolic_bp_plausible", "observation_code <> '8480-6' OR value_numeric BETWEEN 60 AND 260")
def observations():
    return (
        spark.read.table("adhereiq.bronze.observations")
        .select(
            F.col("PATIENT").alias("patient_id"),
            F.col("ENCOUNTER").alias("encounter_id"),
            F.col("CATEGORY").alias("category"),                       # vital-signs, laboratory, ...
            F.col("CODE").alias("observation_code"),                   # LOINC
            F.col("DESCRIPTION").alias("observation_description"),
            F.expr("try_cast(DATE AS TIMESTAMP)").alias("observed_ts"),
            F.col("VALUE").alias("value_text"),                        # original value, always kept
            F.expr("try_cast(VALUE AS DOUBLE)").alias("value_numeric"),  # number when possible
            F.col("UNITS").alias("units"),
            F.col("TYPE").alias("value_type"),                         # 'numeric' or 'text'
            F.col("_source_file"),
            F.col("_ingested_at"),
        )
        .dropDuplicates(["patient_id", "encounter_id", "observation_code", "observed_ts", "value_text"])
    )