-- OMOP CDM: DRUG_ERA (continuous periods on the same drug, 30-day persistence window). Grain: drug_era_id.
-- Built from int_drug_episodes, which already implements the gaps-and-islands logic.
select
    {{ to_omop_id('episode_id') }}                    as drug_era_id,
    {{ to_omop_id('patient_id') }}                    as person_id,
    0                                                 as drug_concept_id,             -- ingredient concept: needs vocabulary
    drug_group                                        as drug_group_source_value,     -- e.g. 'semaglutide' or RxNorm code
    episode_start                                     as drug_era_start_date,
    episode_end                                       as drug_era_end_date,
    record_count                                      as drug_exposure_count,
    {{ var("episode_gap_days") }}                     as persistence_window_days
from {{ ref('int_drug_episodes') }}
