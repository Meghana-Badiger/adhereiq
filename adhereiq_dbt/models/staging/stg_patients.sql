-- Staging: one row per patient. Thin layer: select + rename only, no business logic.
select
    patient_id,
    birth_date,
    death_date,
    gender,
    state,
    income
from {{ source('silver', 'patients') }}
