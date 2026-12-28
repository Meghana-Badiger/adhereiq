# Silver: parse FHIR bundles into Patient and MedicationRequest tables
import dlt
from pyspark.sql import functions as F

# Only the outer structure: each entry's "resource" is kept as raw JSON text
BUNDLE_SCHEMA = "entry ARRAY<STRUCT<resource: STRING>>"


@dlt.view(comment="One row per FHIR resource, exploded from bundles.")
def fhir_resources():
    return (
        spark.read.table("adhereiq.bronze.fhir_bundles")
        .select(F.from_json("bundle_json", BUNDLE_SCHEMA).alias("bundle"), "_source_file")
        .select(F.explode("bundle.entry").alias("entry"), "_source_file")         # 1 row per entry
        .select(
            F.col("entry.resource").alias("resource_json"),                        # the resource as text
            F.get_json_object("entry.resource", "$.resourceType").alias("resource_type"),
            "_source_file",
        )
    )


def jget(path: str, col: str = "resource_json"):
    """Shortcut: extract one field from a JSON text column, e.g. jget('$.id')."""
    return F.get_json_object(col, path)


@dlt.table(name="fhir_patients", comment="Patients parsed from FHIR Patient resources.")
@dlt.expect_or_drop("patient_id_present", "patient_id IS NOT NULL")
@dlt.expect_or_drop("birth_date_valid", "birth_date IS NOT NULL")
def fhir_patients():
    return (
        spark.read.table("fhir_resources")
        .filter("resource_type = 'Patient'")
        .select(
            jget("$.id").alias("patient_id"),
            jget("$.gender").alias("gender"),
            F.expr("try_cast(get_json_object(resource_json, '$.birthDate') AS DATE)").alias("birth_date"),
            F.expr("try_cast(get_json_object(resource_json, '$.deceasedDateTime') AS TIMESTAMP)").alias("deceased_ts"),
            jget("$.address[0].state").alias("state"),
            "_source_file",
        )
    )


@dlt.view(comment="FHIR Medication resources: lookup for MedicationRequest.medicationReference.")
def fhir_medication_lookup():
    return (
        spark.read.table("fhir_resources")
        .filter("resource_type = 'Medication'")
        .select(
            jget("$.id").alias("medication_id"),
            jget("$.code.coding[0].code").alias("ref_drug_code"),       # RxNorm code
            jget("$.code.coding[0].display").alias("ref_drug_name"),
        )
        .dropDuplicates(["medication_id"])                              # one row per Medication
    )


@dlt.table(name="fhir_medication_requests", comment="Prescriptions parsed from FHIR MedicationRequest resources.")
@dlt.expect_or_drop("request_id_present", "medication_request_id IS NOT NULL")
@dlt.expect_or_drop("patient_present", "patient_id IS NOT NULL")
@dlt.expect("drug_code_present", "drug_code IS NOT NULL")          # warn only: should now be 0 failures
def fhir_medication_requests():
    requests = (
        spark.read.table("fhir_resources")
        .filter("resource_type = 'MedicationRequest'")
        .select(
            jget("$.id").alias("medication_request_id"),
            F.regexp_replace(jget("$.subject.reference"), "^urn:uuid:", "").alias("patient_id"),
            jget("$.status").alias("status"),
            jget("$.intent").alias("intent"),
            jget("$.medicationCodeableConcept.coding[0].code").alias("inline_drug_code"),     # form 1: inline
            jget("$.medicationCodeableConcept.coding[0].display").alias("inline_drug_name"),
            F.regexp_replace(jget("$.medicationReference.reference"), "^urn:uuid:", "")       # form 2: pointer
             .alias("medication_ref_id"),
            F.expr("try_cast(get_json_object(resource_json, '$.authoredOn') AS TIMESTAMP)").alias("authored_ts"),
            "_source_file",
        )
    )
    lookup = spark.read.table("fhir_medication_lookup")

    return (
        requests.join(lookup, requests.medication_ref_id == lookup.medication_id, "left")  # resolve pointers
        .select(
            "medication_request_id", "patient_id", "status", "intent",
            F.coalesce("inline_drug_code", "ref_drug_code").alias("drug_code"),   # whichever form exists
            F.coalesce("inline_drug_name", "ref_drug_name").alias("drug_name"),
            F.when(F.col("inline_drug_code").isNotNull(), "inline")
             .when(F.col("ref_drug_code").isNotNull(), "reference")
             .otherwise("unresolved").alias("medication_source"),                # lineage of the code
            "authored_ts", "_source_file",
        )
    )