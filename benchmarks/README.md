# Benchmarks

All models share the same cohorts, frozen splits, fold-wise preprocessing,
configuration selection rule and metrics (`benchmarks/common/`).
Only the model itself and its hyper-parameter grid differ.

## Models

| Model | Folder | Reference |
|---|---|---|
| PMW | [`pmw/`](pmw/) | Yang S, Xin Z, Cheng W, *et al.* Photoreceptor metabolic window unveils eye–body interactions. *Nat Commun* 16, 697 (2025). [doi:10.1038/s41467-024-55035-x](https://doi.org/10.1038/s41467-024-55035-x) |

Note: PMW is re-implemented from the paper's description and adapted for classification; it is not an exact reproduction.
