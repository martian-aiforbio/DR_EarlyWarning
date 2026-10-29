"""
TabPFN (tabular foundation model; Hollmann et al., Nature 2025), checkpoint pinned by VERSION.
Pretrained, not trained on our data: fit() gives the training fold as context, predict_proba() is in-context inference.
Shared cohorts / split / fold-wise preprocessing / selection rule with PMW (benchmarks/common); only the model differs.
balance_probabilities=True plays the role of PMW's class-weighted loss; n_estimators is fixed, not tuned.
"""
from tabpfn import TabPFNClassifier, load_fitted_tabpfn_model, save_fitted_tabpfn_model
from tabpfn.constants import ModelVersion

VERSION, N_ESTIMATORS = ModelVersion.V3_5, 32


class TabPFN:
    def __init__(self, seed=0):
        self.clf = TabPFNClassifier.create_default_for_version(
            VERSION, n_estimators=N_ESTIMATORS, balance_probabilities=True, random_state=seed)

    def fit(self, Xtr, ytr, Xva=None, yva=None):   # validation part is only used by protocol for selecting K
        self.clf.fit(Xtr, ytr)
        return self

    def predict_proba(self, X):
        return self.clf.predict_proba(X)

    def save(self, d):                             # fitted state without the foundation weights
        save_fitted_tabpfn_model(self.clf, d / "model.tabpfn_fit")

    @classmethod
    def load(cls, d):
        m = cls.__new__(cls)
        m.clf = load_fitted_tabpfn_model(d / "model.tabpfn_fit")
        return m