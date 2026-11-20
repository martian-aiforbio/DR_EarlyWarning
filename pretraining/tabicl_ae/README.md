# TabICL encoder + decoder (route A)

Latent space for the flow-matching disease trajectory. The encoder is the pretrained TabICLv2 checkpoint
(synthetic SCM prior only), kept frozen; a linear projection and a decoder are trained on the development set.
Same cohorts, frozen splits and fold-wise preprocessing as `benchmarks/` (fluid = joint).

```
python -m pretraining.tabicl_ae.run cv    --cohort metabolomics_dr69
python -m pretraining.tabicl_ae.run final --cohort metabolomics_dr69 --latent <from cv_summary.csv> --cv-run <cv folder>
python -m pretraining.tabicl_ae.run cv    --cohort proteomics_dr118 --k 128      # and --k all
python -m pretraining.tabicl_ae.run final ... --method pca                         # PCA latent, same output format
```

`cv` compares, per latent size: `tabicl_ae` (frozen TabICL + projection + decoder), `real_only_ae` (same decoder,
encoder trained on our data only), `pca` and `mean` (always predicting the training mean).

## For flow matching

`final` writes to `results/tabicl_ae/<cohort>/final_<method>_k<k>_latent<l>_<time>/` (not in git, share privately):

| file | content |
|---|---|
| `z_table.csv` | patient_id, subset (development / test), label, z1..zL; standardised with development mean / SD |
| `decoder.pt` | decoder (TabICL-AE weights, or PCA components) + feature names + scaling, for `model.decode_profiles` |
| `meta.json` | TabICL version and checkpoint, context, epochs, input hashes, test_ids_hash |
| `test_scores.csv` | test-set scores of all methods (looked at once) |

Train flow matching on the development rows only; test rows are for evaluation. Back to profiles:

```python
from pretraining.tabicl_ae.model import decode_profiles     # needs only torch + pandas
prof = decode_profiles("decoder.pt", z)  # z: (n, L) array, same scale as z_table.csv
prof["plasma"], prof["vitreous"]         # DataFrames; metabolomics: log1p intensity, proteomics: NPX
```

New patients: encode them the same way as `final` does (same checkpoint, preprocessing fitted on and context = the development set; both are deterministic).
