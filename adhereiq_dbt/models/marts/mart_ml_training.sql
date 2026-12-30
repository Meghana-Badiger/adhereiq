-- Mart (Gold table): ML training set = point-in-time features + label.
-- Grain: one row per semaglutide patient-episode with an OBSERVABLE 365-day outcome.
-- Censored patients (death / data cutoff before day 365) are excluded: their true answer is unknown.

select
    f.*,                                                     -- all features (computed before index_date)
    cast(p.discontinued_365 as int) as label                 -- 1 = stopped within 365 days, 0 = persisted
from {{ ref('int_baseline_features') }} f
join {{ ref('mart_patient_persistence') }} p
  on f.episode_id = p.episode_id
where p.label_observable                                     -- exclude censored patients
  -- Minimum follow-up eligibility: only patients who COULD be followed a full year.
  -- Without this, recent starters keep only their early stoppers (censoring bias).
  and f.index_date <= date_sub(cast('{{ var("data_cutoff_date") }}' as date), {{ var("pdc_window_days") }} - 1)
