# adhereiq_dbt: Gold layer

dbt project that turns the Silver tables into analytics-ready Gold tables in Unity Catalog
(`adhereiq.gold*` schemas). Runs inside the Databricks job as `dbt build` (models + tests).

| Folder | Materialization | Purpose |
|---|---|---|
| `models/staging` | views | One clean model per Silver source (`stg_patients`, `stg_medications`, …) |
| `models/intermediate` | views | `int_drug_episodes` (gaps-and-islands, 30-day grace), `int_pharmacy_fills`, `int_baseline_features` (point-in-time) |
| `models/marts` | tables | `mart_patient_pdc`, `mart_patient_persistence` (censoring), `feat_patient_baseline`, `mart_ml_training` |
| `models/marts/omop` | tables | OMOP CDM subset: `person`, `drug_exposure`, `drug_era`, `condition_occurrence`, `visit_occurrence`, `observation_period` |
| `tests` | — | Singular tests: no feature leakage, full follow-up for training labels, valid episode dates, PDC in [0, 1], plausible lab values |

Key settings live in `dbt_project.yml` vars: `episode_gap_days` (30), `days_supply` (28),
`pdc_window_days` (365), `adherence_threshold` (0.8), `data_cutoff_date`.

```bash
dbt build          # run models + tests
dbt docs generate  # lineage graph and column docs
```
