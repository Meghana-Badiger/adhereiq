# Silver: cleaned, typed patients
import dlt                                   # Lakeflow Declarative Pipelines API
from pyspark.sql import functions as F

@dlt.table(
    name="patients",                          # creates adhereiq.silver.patients
    comment="Cleaned, typed Synthea patients (direct identifiers removed)."
)
@dlt.expect_or_drop("patient_id_present", "patient_id IS NOT NULL")      # no ID = unusable row
@dlt.expect_or_drop("birth_date_valid", "birth_date IS NOT NULL")        # unparseable birth date
@dlt.expect("death_after_birth", "death_date IS NULL OR death_date >= birth_date")  # warn only
@dlt.expect("income_non_negative", "income IS NULL OR income >= 0")      # warn only
def patients():
    return (
        spark.read.table("adhereiq.bronze.patients")           # read Bronze (all text)
        .select(
            F.col("Id").alias("patient_id"),
            F.to_date("BIRTHDATE").alias("birth_date"),          # text → DATE
            F.to_date("DEATHDATE").alias("death_date"),          # NULL if alive
            F.col("GENDER").alias("gender"),
            F.col("RACE").alias("race"),
            F.col("ETHNICITY").alias("ethnicity"),
            F.col("STATE").alias("state"),
            F.col("COUNTY").alias("county"),
            F.col("ZIP").alias("zip"),
            F.col("INCOME").cast("int").alias("income"),         # text → INT
            F.col("_source_file"),                               # keep lineage from Bronze
            F.col("_ingested_at"),
        )
        .dropDuplicates(["patient_id"])                          # one row per patient
    )