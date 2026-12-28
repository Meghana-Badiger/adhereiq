-- Mart (Gold table): one row per semaglutide patient-episode with 365-day persistence outcome.
-- Censoring: patients who die or reach the data cutoff before day 365 WITHOUT stopping have an unknown outcome.
-- label_observable = TRUE only for 'discontinued' and 'persisted' (safe to use as ML training labels).

with base as (
    select
        e.episode_id,
        e.patient_id,
        e.episode_start                                                   as index_date,
        e.episode_end,
        e.is_ongoing,
        p.death_date,
        date_add(e.episode_start, {{ var("pdc_window_days") }} - 1)        as day_365,
        cast('{{ var("data_cutoff_date") }}' as date)                      as cutoff_date
    from {{ ref('int_drug_episodes') }} e
    join {{ ref('stg_patients') }} p
      on e.patient_id = p.patient_id
    where e.drug_group = 'semaglutide'
),

flags as (
    select
        *,
        least(day_365, coalesce(death_date, cutoff_date), cutoff_date)     as follow_up_end,   -- last observable day
        (not is_ongoing)
          and (death_date is null
               or episode_end < date_sub(death_date, {{ var("death_stop_window_days") }}))
                                                                           as stopped_by_choice -- not death-related
    from base
),

outcomes as (
    select
        *,
        case
            when stopped_by_choice and episode_end <= follow_up_end                  then 'discontinued'
            when follow_up_end = day_365                                             then 'persisted'
            when death_date is not null and follow_up_end = death_date               then 'censored_death'
            else                                                                          'censored_cutoff'
        end as outcome_365
    from flags
)

select
    patient_id,
    episode_id,
    index_date,
    episode_end,
    death_date,
    follow_up_end,
    datediff(least(episode_end, follow_up_end), index_date) + 1    as persistence_days,   -- days on therapy (max 365)
    outcome_365,
    outcome_365 = 'discontinued'                                   as discontinued_365,    -- ML target
    outcome_365 in ('discontinued', 'persisted')                   as label_observable     -- usable for training
from outcomes
