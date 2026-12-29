-- Feature table (Gold): point-in-time baseline features, ONE row per episode, NO label.
-- The PRIMARY KEY added in post_hook makes this a Unity Catalog feature table
-- (usable with Databricks Feature Engineering: feature lookups + lineage to models).
{{ config(
    materialized = 'table',
    post_hook = [
        "ALTER TABLE {{ this }} ALTER COLUMN episode_id SET NOT NULL",
        "ALTER TABLE {{ this }} ADD CONSTRAINT feat_patient_baseline_pk PRIMARY KEY (episode_id)"
    ]
) }}

select *
from {{ ref('int_baseline_features') }}
