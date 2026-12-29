-- Singular test (leakage guard): no feature may come from on/after the index date.
-- Returns rows where the latest lab used as a feature is dated on or after therapy start.
select episode_id, index_date, latest_hba1c_date
from {{ ref('int_baseline_features') }}
where latest_hba1c_date >= index_date
   or days_since_last_hba1c <= 0
