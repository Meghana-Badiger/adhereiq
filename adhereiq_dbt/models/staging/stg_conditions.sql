-- Staging: one row per diagnosis record.
select
    md5(concat_ws('|', patient_id, encounter_id, condition_code, cast(start_date as string))) as condition_id,
    patient_id,
    encounter_id,
    condition_code,
    condition_description,
    start_date,
    stop_date
from {{ source('silver', 'conditions') }}
