-- Singular test: returns the BAD rows. dbt passes the test when this query returns 0 rows.
-- Rule: an episode can never end before it starts, and must contain at least one record.
select
    episode_id,
    episode_start,
    episode_end,
    record_count
from {{ ref('int_drug_episodes') }}
where episode_end < episode_start
   or record_count < 1
