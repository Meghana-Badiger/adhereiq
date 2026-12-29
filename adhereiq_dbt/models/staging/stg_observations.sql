-- Staging: one row per lab/vital measurement (observation).
select
    patient_id,
    encounter_id,
    observation_code,                         -- LOINC code (lab test type)
    observation_description,
    value_numeric,
    units,
    observed_ts,
    cast(observed_ts as date) as observed_date
from {{ source('silver', 'observations') }}
