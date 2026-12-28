-- OMOP CDM: PERSON (one row per patient). Grain: person_id.
select
    {{ to_omop_id('patient_id') }}                 as person_id,
    case gender when 'M' then 8507                 -- OMOP standard concept: MALE
                when 'F' then 8532                 -- OMOP standard concept: FEMALE
                else 0 end                         as gender_concept_id,
    year(birth_date)                               as year_of_birth,
    month(birth_date)                              as month_of_birth,
    day(birth_date)                                as day_of_birth,
    cast(birth_date as timestamp)                  as birth_datetime,
    0                                              as race_concept_id,       -- 0 = not mapped (no vocabulary loaded)
    0                                              as ethnicity_concept_id,
    patient_id                                     as person_source_value,   -- original Synthea UUID
    gender                                         as gender_source_value
from {{ ref('stg_patients') }}
