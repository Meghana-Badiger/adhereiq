-- Intermediate: one row per continuous therapy episode (patient x drug group).
-- Gaps-and-islands: records within `episode_gap_days` of the running max end date join the same episode.

with meds as (
    select
        patient_id,
        case                                                   -- roll dose strengths up to one therapy
            when drug_code in ('2619154', '2398842') then 'semaglutide'
            else drug_code
        end                                                    as drug_group,
        start_date,
        coalesce(stop_date, cast('{{ var("data_cutoff_date") }}' as date)) as end_date,  -- ongoing -> cutoff
        is_ongoing,
        dispenses
    from {{ ref('stg_medications') }}
),

ordered as (                                                   -- stage 1: running max end of EARLIER rows
    select
        *,
        max(end_date) over (
            partition by patient_id, drug_group
            order by start_date, end_date
            rows between unbounded preceding and 1 preceding
        ) as prev_max_end
    from meds
),

flagged as (                                                   -- stage 2: 1 = starts a new episode
    select
        *,
        case
            when prev_max_end is null
              or start_date > date_add(prev_max_end, {{ var("episode_gap_days") }})
            then 1 else 0
        end as is_new_episode
    from ordered
),

numbered as (                                                  -- stage 3: running sum = episode number
    select
        *,
        sum(is_new_episode) over (
            partition by patient_id, drug_group
            order by start_date, end_date
            rows between unbounded preceding and current row
        ) as episode_number
    from flagged
)

select                                                         -- stage 4: collapse each island
    md5(concat_ws('|', patient_id, drug_group, cast(episode_number as string))) as episode_id,
    patient_id,
    drug_group,
    episode_number,
    min(start_date)                                   as episode_start,
    max(end_date)                                     as episode_end,
    datediff(max(end_date), min(start_date)) + 1      as episode_days,
    max(case when is_ongoing then 1 else 0 end) = 1   as is_ongoing,
    count(*)                                          as record_count,
    sum(dispenses)                                    as total_dispenses
from numbered
group by patient_id, drug_group, episode_number