# DR_EarlyWarning

Single- vs cross-biofluid classification benchmarks for diabetic retinopathy
(metabolomics: non-DM vs PDR; proteomics: non-DM / non-DR / PDR).

## Layout

```
data_processing/   raw data -> standard per-cohort tables + frozen split (one folder per cohort)
benchmarks/        models trained and evaluated on those tables (one folder per model)
ablation/          mechanism studies, independent of the cohorts (see ablation/tabpfn/)
pretraining/       latent space for flow matching (frozen TabICL encoder + decoder; see pretraining/tabicl_ae/README.md)
```

`benchmarks/` never reads raw files; the only interface between the two folders is `processed/<cohort>/`.

## Data

Raw data are not included. Set `DR_DATA_ROOT` to the data folder (default: the folder that contains this repo):

```
<data root>/
├── metabolomics_data/                          # raw, not in this repo
├── proteomics_data/                            # raw, not in this repo
├── processed/<cohort>/                         # written by data_processing
├── results/<model>/<cohort>/<fluid>/run_*/     # written by benchmarks
└── <this repo>/
```

## Run (from the repo root)

1. Data processing, once per cohort (`metabolomics_dr69`, `proteomics_dr118`):

   ```
   python -m data_processing.<cohort>.build_cohort
   python -m data_processing.<cohort>.build_features
   python -m data_processing.make_split --cohort <cohort>
   python -m data_processing.baseline_table --cohort <cohort>
   ```

2. Benchmarks, per cohort and fluid (`plasma`, `vitreous`, `joint`):

   ```
   python -m benchmarks.pmw.run check --cohort <cohort> --fluid <fluid>
   python -m benchmarks.pmw.run train --cohort <cohort> --fluid <fluid> --smoke
   python -m benchmarks.pmw.run train --cohort <cohort> --fluid <fluid>
   python -m benchmarks.pmw.run evaluate --run <run dir printed by train>
   ```

   Other models use the same commands with their own folder, e.g. `python -m benchmarks.tabpfn.run ...`

3. Figures and summary table: `python -m benchmarks.compare.plot_roc_pr_all`

Experiments: M-P / M-V / M-PV = `metabolomics_dr69` × plasma / vitreous / joint;
P-P / P-V / P-PV = `proteomics_dr118` × plasma / vitreous / joint.

The results of the original analysis were produced by tag `v0.1-pmw-original` (flat layout, before this restructure).
