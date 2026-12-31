-- Singular test: key lab/vital values must be clinically plausible.
-- HbA1c 4-20 %, BMI 10-80 kg/m2, systolic BP 60-260 mmHg. Any row returned = test fails.
select patient_id, observation_code, value_numeric, observed_ts
from {{ ref('stg_observations') }}
where (observation_code = '4548-4'  and value_numeric not between 4  and 20)
   or (observation_code = '39156-5' and value_numeric not between 10 and 80)
   or (observation_code = '8480-6'  and value_numeric not between 60 and 260)
