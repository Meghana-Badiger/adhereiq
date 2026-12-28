-- Singular test: persistence must be between 1 and the window length,
-- and a discontinuation must happen on or before the last observable day.
select episode_id, persistence_days, outcome_365, episode_end, follow_up_end
from {{ ref('mart_patient_persistence') }}
where persistence_days < 1
   or persistence_days > {{ var("pdc_window_days") }}
   or (outcome_365 = 'discontinued' and episode_end > follow_up_end)
