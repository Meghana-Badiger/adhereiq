-- Singular test: every training row must have a full possible follow-up window (no censoring bias).
select episode_id, index_date
from {{ ref('mart_ml_training') }}
where date_add(index_date, {{ var("pdc_window_days") }} - 1) > cast('{{ var("data_cutoff_date") }}' as date)
