# Benchmarks

All models share the same cohorts, frozen splits, fold-wise preprocessing,
configuration selection rule and metrics (`benchmarks/common/`).
Only the model itself and its hyper-parameter grid differ.

## Models

| Model | Folder | Reference |
|---|---|---|
| PMW | [`pmw/`](pmw/) | Yang S, Xin Z, Cheng W, *et al.* Photoreceptor metabolic window unveils eye–body interactions. *Nat Commun* 16, 697 (2025). [doi:10.1038/s41467-024-55035-x](https://doi.org/10.1038/s41467-024-55035-x) |
| TabPFN | [`tabpfn/`](tabpfn/) | Hollmann N, *et al.* Accurate predictions on small data with a tabular foundation model. *Nature* (2025). [doi:10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6)<br>Jäger *et al.* TabPFN-3.5: Technical Report. arXiv:2609.17895 (2026). [arXiv:2609.17895](https://arxiv.org/abs/2609.17895) |

Note: PMW is re-implemented from the paper's description and adapted for classification; it is not an exact reproduction.
TabPFN uses the official `tabpfn` package with the pretrained TabPFN-3.5 checkpoint (`ModelVersion.V3_5`); it is not trained on our data.
