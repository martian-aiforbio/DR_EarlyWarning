"""
Fold-wise preprocessing: fitted on the training part of each fold only, then applied to that fold's validation part
and (after freezing) to the test set. Two recipes by omics:
  metabolomics: log1p -> median imputation -> drop constant features -> top-K by variance (sorted by variance) -> standardise
  proteomics:   drop features > 20% missing -> median imputation -> drop constant features -> top-K by variance
                (original column order) -> standardise (NPX is already log2)
  metabolomics_log2_batch (multi-batch, already QC-normalised log2, e.g. metabolomics_gwdr):
                top-K by pooled within-batch variance (before scaling) -> batch-wise centring and scaling (mean / SD
                of each batch in the training fold; the "batch" column is then dropped) -> median imputation ->
                drop constant features -> standardise
With fluid="joint", each fluid has its own pipeline and the outputs are concatenated, so K=64 gives 64 + 64 features.
The two recipes order the top-K features differently; PMW's feature-identity embedding is tied to position,
so they are kept as they are rather than merged.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.feature_selection import SelectKBest, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

MAX_MISSING = 0.2


class TopKVar(BaseEstimator, TransformerMixin):
    """Keep the top-K features by training-fold variance (after log, before scaling); k="all" keeps all."""
    def __init__(self, k=32):
        self.k = k

    def fit(self, X, y=None):
        self.cols_ = X.columns if self.k == "all" else X.var().nlargest(self.k).index
        return self

    def transform(self, X):
        return X[self.cols_]

    def get_feature_names_out(self, *_):
        return np.asarray(self.cols_)


class MissingFilter(BaseEstimator, TransformerMixin):
    """Drop features whose missing rate in the training fold exceeds MAX_MISSING."""
    def fit(self, X, y=None):
        self.cols_ = X.columns[X.isna().mean() <= MAX_MISSING]
        return self

    def transform(self, X):
        return X[self.cols_]

    def get_feature_names_out(self, *_):
        return np.asarray(self.cols_)


class BatchScaler(BaseEstimator, TransformerMixin):
    """Fold-wise batch correction: centre and scale each feature with its batch's mean / SD from the training fold
    (location / scale as in ComBat, without empirical Bayes); the "batch" column is dropped.
    Top-K selection is done here, by pooled within-batch variance of the training fold BEFORE scaling (after batch-wise
    scaling every feature has the same variance and can no longer be ranked); k="all" keeps all."""
    def __init__(self, k="all"):
        self.k = k

    def fit(self, X, y=None):
        g = X.drop(columns="batch").groupby(X.batch)
        self.mu_, self.sd_ = g.mean(), g.std().replace(0, 1).fillna(1)
        n = g.count()
        within = (g.var() * (n - 1)).sum() / (n.sum() - g.ngroups)          # pooled within-batch variance
        self.cols_ = within.index if self.k == "all" else within.nlargest(self.k).index
        return self

    def transform(self, X):
        Z = (X.drop(columns="batch") - self.mu_.loc[X.batch].values) / self.sd_.loc[X.batch].values
        return Z[self.cols_]

    def get_feature_names_out(self, *_):
        return np.asarray(self.cols_)


def variance(X, y):  # label-free variance score for SelectKBest
    return np.var(X, axis=0)


def single(omics, k):
    if omics == "metabolomics":
        return make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                             SimpleImputer(strategy="median"), VarianceThreshold(0.0), TopKVar(k), StandardScaler())
    if omics == "proteomics":
        return make_pipeline(MissingFilter(), SimpleImputer(strategy="median"), VarianceThreshold(0.0),
                             SelectKBest(variance, k=k), StandardScaler())
    if omics == "metabolomics_log2_batch":
        return make_pipeline(BatchScaler(k), SimpleImputer(strategy="median"), VarianceThreshold(0.0), StandardScaler())
    raise ValueError(f"no preprocessing recipe for {omics}")


def make_pre(omics, k, fluid, fluids):
    if fluid != "joint":
        return single(omics, k).set_output(transform="pandas")
    return ColumnTransformer([(f, single(omics, k), make_column_selector(f"^{f}__")) for f in fluids],
                             verbose_feature_names_out=False).set_output(transform="pandas")