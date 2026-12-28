-- Mart (Gold table): one row per semaglutide patient-episode with PDC (Proportion of Days Covered).
-- PDC = distinct days covered by fills / days in the measurement window.
-- Window = index date (therapy start) for pdc_window_days, cut short at death or the data cutoff.

with cohort as (                                                   -- one row per semaglutide episode
    select
        e.episode_id,
        e.patient_id,
        e.episode_start                                            as index_date,
        e.episode_end,
        least(                                                     -- window end = earliest of:
            date_add(e.episode_start, {{ var("pdc_window_days") }} - 1),   -- 365 days after index
            coalesce(p.death_date, cast('{{ var("data_cutoff_date") }}' as date)),  -- death
            cast('{{ var("data_cutoff_date") }}' as date)                    -- end of data
        )                                                          as window_end
    from {{ ref('int_drug_episodes') }} e
    join {{ ref('stg_patients') }} p
      on e.patient_id = p.patient_id
    where e.drug_group = 'semaglutide'
),

window_days as (                                                   -- calendar spine: one row per day in window
    select
        episode_id,
        explode(sequence(index_date, window_end)) as calendar_day
    from cohort
),

covered_days as (                                                  -- a day is covered if ANY fill's supply includes it
    select
        d.episode_id,
        count(distinct d.calendar_day) as days_covered             -- distinct: overlapping fills never double count
    from window_days d
    join {{ ref('int_pharmacy_fills') }} f
      on d.episode_id = f.episode_id
     and d.calendar_day between f.fill_date and date_add(f.fill_date, f.days_supply - 1)
    group by d.episode_id
),

fill_stats as (                                                    -- fills that happened inside the window
    select
        f.episode_id,
        count(*)                         as fills_in_window,
        sum(cast(f.is_late as int))      as late_fills_in_window
    from {{ ref('int_pharmacy_fills') }} f
    join cohort c
      on f.episode_id = c.episode_id
     and f.fill_date <= c.window_end
    group by f.episode_id
)

select
    c.patient_id,
    c.episode_id,
    c.index_date,
    c.window_end,
    datediff(c.window_end, c.index_date) + 1                                    as window_days,
    datediff(c.window_end, c.index_date) + 1 = {{ var("pdc_window_days") }}     as has_full_window,
    coalesce(cd.days_covered, 0)                                                as days_covered,
    round(coalesce(cd.days_covered, 0) / (datediff(c.window_end, c.index_date) + 1), 4) as pdc,
    coalesce(cd.days_covered, 0) / (datediff(c.window_end, c.index_date) + 1)
        >= {{ var("adherence_threshold") }}                                     as is_adherent,
    coalesce(fs.fills_in_window, 0)                                             as fills_in_window,
    coalesce(fs.late_fills_in_window, 0)                                        as late_fills_in_window
from cohort c
left join covered_days cd on c.episode_id = cd.episode_id
left join fill_stats  fs  on c.episode_id = fs.episode_id
