# DR_EarlyWarning

PMW-inspired single- vs cross-biofluid classification for diabetic retinopathy
(metabolomics: non-DM vs PDR; proteomics: non-DM / non-DR / PDR).

Raw data are not included. Expected layout (or set `PMW_DATA_ROOT`):

```
<data root>/
├── metabolomics_data/
├── proteomics_data/
├── pmw_biofluid_project/     # splits, runs, figures are written here
└── <this repo>/
```

Experiments: M-P / M-V / M-PV (metabolomics), P-P / P-V / P-PV (proteomics).

Run order:
1. `python met_plasma_pmw.py split` and `python prot_plasma_pmw.py split` (once per cohort)
2. `python <script>.py check` → `train --smoke` → `train` → `evaluate --run <run dir>`
3. `python plot_roc_pr_all.py`, `python met_table.py`, `python prot_table.py`

`prot_vitreous_pmw.py` and `prot_joint_pmw.py` import `prot_plasma_pmw.py`; keep them in the same folder.
