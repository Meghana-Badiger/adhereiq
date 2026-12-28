-- Intermediate: one row per (simulated) pharmacy fill for semaglutide episodes.
-- Fills are derived from episodes (28-day pens) with deterministic, rule-based late refills.
-- SIMULATED DATA: Synthea has no pharmacy-claim level data; see is_simulated.

with sema as (                                                    -- semaglutide episodes + patient attributes
    select
        e.episode_id,
        e.patient_id,
        e.episode_start,
        e.episode_end,
        e.episode_days,
        p.income,
        floor(datediff(e.episode_start, p.birth_date) / 365.25) as age_at_start
    from {{ ref('int_drug_episodes') }} e
    join {{ ref('stg_patients') }} p
      on e.patient_id = p.patient_id
    where e.drug_group = 'semaglutide'
),

risk as (                                                          -- late-fill probability (0-100) per patient
    select
        *,
        {{ var("late_fill_base_pct") }}
          + case when coalesce(income, 999999) <= 40000 then 15 else 0 end   -- cost barrier
          + case when age_at_start >= 65 then 10 else 0 end                  -- age factor
          as late_fill_pct
    from sema
),

planned as (                                                       -- stage 1: one row per planned fill
    select
        *,
        explode(sequence(0, cast(ceil(episode_days / {{ var("days_supply") }}) as int) - 1)) as fill_number
    from risk
),

delays as (                                                        -- stage 2: deterministic late refills
    select
        *,
        case
            when fill_number > 0
             and pmod(xxhash64(patient_id, fill_number, 'late'), 100) < late_fill_pct
            then 3 + pmod(xxhash64(patient_id, fill_number, 'days'), 21)      -- 3 to 23 days late
            else 0
        end as delay_days
    from planned
),

dated as (                                                         -- stage 3: delays push later fills back
    select
        *,
        date_add(
            episode_start,
            cast(
                fill_number * {{ var("days_supply") }}
                + sum(delay_days) over (
                    partition by episode_id
                    order by fill_number
                    rows between unbounded preceding and current row
                  )
            as int)
        ) as fill_date
    from delays
)

select                                                             -- stage 4: keep fills inside the episode
    md5(concat_ws('|', episode_id, cast(fill_number as string))) as fill_id,
    episode_id,
    patient_id,
    fill_number,
    fill_date,
    {{ var("days_supply") }}   as days_supply,
    delay_days,
    delay_days > 0             as is_late,
    late_fill_pct,
    true                       as is_simulated
from dated
where fill_date <= episode_end
