-- OMOP CDM: VISIT_OCCURRENCE (one row per encounter). Grain: visit_occurrence_id.
select
    {{ to_omop_id('encounter_id') }}                  as visit_occurrence_id,
    {{ to_omop_id('patient_id') }}                    as person_id,
    case
        when encounter_class = 'inpatient'                    then 9201   -- Inpatient Visit
        when encounter_class in ('emergency', 'urgentcare')   then 9203   -- Emergency Room Visit
        when encounter_class in ('ambulatory', 'outpatient',
                                 'wellness', 'virtual')       then 9202   -- Outpatient Visit
        else 0
    end                                               as visit_concept_id,
    visit_start_date,
    start_ts                                          as visit_start_datetime,
    coalesce(visit_end_date, visit_start_date)        as visit_end_date,
    stop_ts                                           as visit_end_datetime,
    {{ ehr_type_concept_id() }}                       as visit_type_concept_id,
    encounter_class                                   as visit_source_value
from {{ ref('stg_encounters') }}
