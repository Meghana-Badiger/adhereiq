-- Staging: one row per encounter (visit).
select
    encounter_id,
    patient_id,
    encounter_class,
    encounter_code,
    encounter_description,
    cast(start_ts as date) as visit_start_date,
    cast(stop_ts  as date) as visit_end_date,
    start_ts,
    stop_ts
from {{ source('silver', 'encounters') }}
