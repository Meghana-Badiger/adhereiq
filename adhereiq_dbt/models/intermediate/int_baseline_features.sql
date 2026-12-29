-- Intermediate: ML features per semaglutide patient, POINT-IN-TIME as of the index date.
-- Index date = therapy start. Every feature uses ONLY events strictly BEFORE the index date (no leakage).

with cohort as (                                           -- one row per patient starting semaglutide
    select episode_id, patient_id, episode_start as index_date
    from {{ ref('int_drug_episodes') }}
    where drug_group = 'semaglutide'
),

labs as (                                                  -- lab results BEFORE index, newest first
    select
        c.episode_id,
        o.observation_code,
        o.value_numeric,
        o.observed_date,
        row_number() over (
            partition by c.episode_id, o.observation_code
            order by o.observed_ts desc
        ) as rn                                            -- rn = 1 -> latest result before index
    from cohort c
    join {{ ref('stg_observations') }} o
      on o.patient_id = c.patient_id
    where o.observation_code in ('4548-4', '39156-5', '8480-6')   -- HbA1c, BMI, systolic BP
      and o.observed_date < c.index_date                   -- POINT-IN-TIME FILTER
      and o.value_numeric is not null
),

latest_labs as (                                           -- pivot: one column per lab
    select
        episode_id,
        max(case when observation_code = '4548-4'  then value_numeric end)  as latest_hba1c,
        max(case when observation_code = '4548-4'  then observed_date end)  as latest_hba1c_date,
        max(case when observation_code = '39156-5' then value_numeric end)  as latest_bmi,
        max(case when observation_code = '8480-6'  then value_numeric end)  as latest_systolic_bp
    from labs
    where rn = 1
    group by episode_id
),

visits as (                                                -- visits in the 365 days BEFORE index
    select
        c.episode_id,
        count(*)                                                                      as n_visits_365d,
        sum(case when e.encounter_class in ('emergency', 'urgentcare') then 1 else 0 end) as n_er_visits_365d
    from cohort c
    join {{ ref('stg_encounters') }} e
      on e.patient_id = c.patient_id
    where e.visit_start_date <  c.index_date               -- POINT-IN-TIME FILTER
      and e.visit_start_date >= date_sub(c.index_date, 365)
    group by c.episode_id
),

conditions as (                                            -- diagnoses ACTIVE on the index date
    select
        c.episode_id,
        count(distinct d.condition_code)                                    as n_active_conditions,
        max(case when d.condition_code = '422650009' then 1 else 0 end)    as has_social_isolation
    from cohort c
    join {{ ref('stg_conditions') }} d
      on d.patient_id = c.patient_id
    where d.start_date < c.index_date                      -- started before index
      and (d.stop_date is null or d.stop_date >= c.index_date)   -- still active at index
    group by c.episode_id
),

diabetes as (                                              -- when was type 2 diabetes first diagnosed?
    select c.episode_id, min(d.start_date) as first_t2d_date
    from cohort c
    join {{ ref('stg_conditions') }} d
      on d.patient_id = c.patient_id
    where d.condition_code = '44054006'
      and d.start_date < c.index_date
    group by c.episode_id
),

medications as (                                           -- OTHER drugs active on the index date
    select
        c.episode_id,
        count(distinct m.drug_code)                                          as n_active_meds,
        max(case when lower(m.drug_name) like '%insulin%' then 1 else 0 end) as on_insulin
    from cohort c
    join {{ ref('stg_medications') }} m
      on m.patient_id = c.patient_id
    where m.start_date < c.index_date
      and (m.stop_date is null or m.stop_date >= c.index_date)
      and m.drug_code not in ('2619154', '2398842')        -- exclude semaglutide itself
    group by c.episode_id
)

select
    c.episode_id,
    c.patient_id,
    c.index_date,
    floor(datediff(c.index_date, p.birth_date) / 365.25)          as age_at_index,
    case when p.gender = 'F' then 1 else 0 end                    as is_female,
    p.income,
    ll.latest_hba1c,
    ll.latest_hba1c_date,
    datediff(c.index_date, ll.latest_hba1c_date)                  as days_since_last_hba1c,
    ll.latest_bmi,
    ll.latest_systolic_bp,
    coalesce(v.n_visits_365d, 0)                                   as n_visits_365d,
    coalesce(v.n_er_visits_365d, 0)                                as n_er_visits_365d,
    coalesce(cn.n_active_conditions, 0)                            as n_active_conditions,
    coalesce(cn.has_social_isolation, 0)                           as has_social_isolation,
    coalesce(md.n_active_meds, 0)                                  as n_active_meds,
    coalesce(md.on_insulin, 0)                                     as on_insulin,
    round(datediff(c.index_date, dm.first_t2d_date) / 365.25, 1)  as years_with_diabetes
from cohort c
join      {{ ref('stg_patients') }} p on p.patient_id  = c.patient_id
left join latest_labs  ll on ll.episode_id = c.episode_id
left join visits       v  on v.episode_id  = c.episode_id
left join conditions   cn on cn.episode_id = c.episode_id
left join diabetes     dm on dm.episode_id = c.episode_id
left join medications  md on md.episode_id = c.episode_id
