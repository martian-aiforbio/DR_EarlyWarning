# TabPFN small-sample ablation (Level B)

Which parts of a TabPFN-style model explain its advantage at small `n_train`?
We pretrain [nanoTabPFN](https://github.com/automl/nanoTabPFN) with individual components
removed or weakened, then compare test AUC on small real datasets.

Independent of `data_processing/` and `benchmarks/`: it does not use the DR cohorts.

## Files

| File | |
|---|---|
| `levelB_ablation.py` | trains all variants, evaluates them, writes tables and the learning-curve figure |
| `model.py`, `train.py` | unmodified nanoTabPFN code (model and prior-dump loader) |

## Variants

All use the nanoTabPFN default size (embedding 96, 4 heads, MLP 192, 3 layers); full pretraining = 2,500 steps.

| Variant | Change vs `full` |
|---|---|
| `full` | none (original nanoTabPFN) |
| `B1_no_pretrain` | no pretraining (random weights) |
| `B2_steps10pct`, `B2_steps50pct` | 10% / 50% of pretraining steps |
| `B4_no_feature_attn` | attention across features removed |
| `B4_uniform_feature_attn` | attention across features forced to uniform weights |
| `B4_per_row` | one token per sample instead of per cell (attention across samples only) |
| `B5_uniform_sample_attn` | attention across samples forced to uniform weights |

B3 (changing the prior) is not implemented yet.
Baselines: logistic regression, random forest, kNN.

## Evaluation

Four scikit-learn datasets made binary (breast cancer, wine class 0 vs rest, iris versicolor vs rest,
diabetes above vs below median), 5 random features each, `n_train` ∈ {10, 20, 50, 100},
20 repeated splits, 3 pretraining seeds. Every model sees the same splits and features.
AUC is averaged over datasets × repeats within a seed, then reported as mean ± SD across seeds.

## Run (from this folder)

Needs the nanoTabPFN prior dump `300k_150x5_2.h5` (~1 GB, not in this repo; see the nanoTabPFN README)
in this folder, plus `h5py` and `schedulefree` on top of the repo requirements.

```
pip install h5py schedulefree
python levelB_ablation.py --quick   # smoke test, a few minutes; results are not meaningful
python levelB_ablation.py           # full run: 8 variants × 3 seeds -> levelB_out/
```

Trained weights are saved to `levelB_out/models/`; re-running skips variants that are already trained.

Outputs in `levelB_out/`:

- `levelB_results.csv`: AUC per dataset × `n_train` × repeat × model × seed
- `levelB_summary.csv`: mean ± SD AUC per model × `n_train`
- `levelB_delta_vs_full.csv`: ΔAUC vs `full`, and small-`n` minus large-`n` effect
- `levelB_learning_curves.png`
