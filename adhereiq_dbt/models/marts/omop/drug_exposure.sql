-- OMOP CDM: DRUG_EXPOSURE (one row per prescription record). Grain: drug_exposure_id.
select
    {{ to_omop_id('medication_id') }}                 as drug_exposure_id,
    {{ to_omop_id('patient_id') }}                    as person_id,
    0                                                 as drug_concept_id,             -- standard concept: needs vocabulary
    start_date                                        as drug_exposure_start_date,
    coalesce(stop_date, cast('{{ var("data_cutoff_date") }}' as date)) as drug_exposure_end_date,
    {{ ehr_type_concept_id() }}                       as drug_type_concept_id,
    dispenses                                         as quantity,
    {{ to_omop_id('encounter_id') }}                  as visit_occurrence_id,
    drug_code                                         as drug_source_value,           -- RxNorm code from source
    drug_name                                         as drug_source_description
from {{ ref('stg_medications') }}
