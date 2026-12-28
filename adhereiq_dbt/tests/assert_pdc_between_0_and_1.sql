-- Singular test: PDC must be a proportion, and covered days can never exceed window days.
select episode_id, pdc, days_covered, window_days
from {{ ref('mart_patient_pdc') }}
where pdc < 0 or pdc > 1 or days_covered > window_days
