-- Reusable macros (like small SQL functions). Called in models as {{ to_omop_id('patient_id') }}.
-- OMOP requires INTEGER ids; we derive a deterministic BIGINT from the source UUID (same input -> same id).
{% macro to_omop_id(col) -%}
    abs(xxhash64({{ col }}))
{%- endmacro %}

-- OMOP type concept 32817 = "EHR": records originate from an electronic health record.
{% macro ehr_type_concept_id() -%}
    32817
{%- endmacro %}
