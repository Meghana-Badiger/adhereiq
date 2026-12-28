-- OMOP CDM: CONDITION_OCCURRENCE (one row per diagnosis record). Grain: condition_occurrence_id.
select
    {{ to_omop_id('condition_id') }}                  as condition_occurrence_id,
    {{ to_omop_id('patient_id') }}                    as person_id,
    0                                                 as condition_concept_id,        -- standard concept: needs vocabulary
    start_date                                        as condition_start_date,
    stop_date                                         as condition_end_date,
    {{ ehr_type_concept_id() }}                       as condition_type_concept_id,
    {{ to_omop_id('encounter_id') }}                  as visit_occurrence_id,
    condition_code                                    as condition_source_value,      -- SNOMED code from source
    condition_description                             as condition_source_description
from {{ ref('stg_conditions') }}
