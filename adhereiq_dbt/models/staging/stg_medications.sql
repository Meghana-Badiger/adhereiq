-- Staging: one row per prescription record (after Silver dedup).
-- Adds a surrogate key because the source has no single ID column.
select
    md5(concat_ws('|', patient_id, encounter_id, drug_code, cast(start_ts as string))) as medication_id,  -- surrogate key
    patient_id,
    encounter_id,
    drug_code,
    drug_name,
    cast(start_ts as date)            as start_date,     -- day grain is enough for adherence logic
    cast(stop_ts  as date)            as stop_date,      -- NULL = still ongoing
    stop_ts is null                   as is_ongoing,
    dispenses,
    total_cost,
    stop_corrected
from {{ source('silver', 'medications') }}
