-- OMOP CDM: OBSERVATION_PERIOD (span during which a person's records are observable). Grain: one per person.
select
    {{ to_omop_id('e.patient_id') }}                                              as observation_period_id,
    {{ to_omop_id('e.patient_id') }}                                              as person_id,
    min(e.visit_start_date)                                                       as observation_period_start_date,
    least(coalesce(max(p.death_date), cast('{{ var("data_cutoff_date") }}' as date)),
          cast('{{ var("data_cutoff_date") }}' as date))                          as observation_period_end_date,
    {{ ehr_type_concept_id() }}                                                   as period_type_concept_id
from {{ ref('stg_encounters') }} e
join {{ ref('stg_patients') }} p
  on e.patient_id = p.patient_id
group by e.patient_id
