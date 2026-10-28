# Data processing

Turns raw files into standard tables under `<data root>/processed/<cohort>/`. Only steps that do not depend on labels
or on the train/test split happen here (pairing, inclusion/exclusion, QC, ID harmonisation, reshaping).
Fold-wise steps (log, imputation, feature selection, scaling) are done inside `benchmarks/`.

## Output per cohort

| File | Content |
|---|---|
| `cohort.json` | omics, class names, fluids |
| `manifest.csv` | `patient_id, label, plasma_sample, vitreous_sample` |
| `clinical.csv` | `patient_id, age, sex` (M / F), for the baseline table |
| `features_<fluid>.csv` | one row per `patient_id`, one column per feature |
| `feature_dictionary_<fluid>.csv` | feature annotations |
| `split/` | frozen test set (20%) and development folds 1–5, shared by all models |
| `baseline_table.xlsx` | age / sex by split and class |

## Cohorts

| Cohort | Classes | Raw inputs |
|---|---|---|
| `metabolomics_dr69` | non-DM / PDR (21 / 48) | `metabolomics_data/血液代谢组学原始数据.xlsx`, `metabolomics_data/玻璃体原始数据.xlsx` |
| `proteomics_dr118` | non-DM / non-DR / PDR (48 / 25 / 45) | `proteomics_data/matrix data/clinical_data 疾病分组(1).csv`, `proteomics_data/Medical History (1).csv`, `proteomics_data/matrix data/Plasma_proteomics.xlsx`, `proteomics_data/matrix data/Vitreous_proteomics.xlsx` |

Run order: `build_cohort` → `build_features` → `make_split` → `baseline_table` (see the top-level README).
`make_split` never overwrites an existing split; it recomputes it and checks that it matches.
