"""
训练折内预处理：每折只在训练折 fit，再用于该折的验证集和（冻结后的）test。两套配方按组学区分：
  代谢组：log1p -> 中位数填补 -> 去常数列 -> 方差 top-K（按方差从大到小排列）-> 标准化
  蛋白组：剔除缺失率 > 20% -> 中位数填补 -> 去常数列 -> 方差 top-K（保持原列顺序）-> 标准化（NPX 已是 log2）
fluid="joint" 时两种体液各自独立走一遍再拼接，K=64 即 64 + 64 个特征。
两套配方的 top-K 排列顺序不同；PMW 的特征身份嵌入与位置绑定，所以保持原样，不合并。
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
    """按训练折方差保留 top-K（log 后、标准化前）；k="all" 或不足 K 时保留全部特征。"""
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
    """剔除训练折缺失率 > MAX_MISSING 的特征。"""
    def fit(self, X, y=None):
        self.cols_ = X.columns[X.isna().mean() <= MAX_MISSING]
        return self

    def transform(self, X):
        return X[self.cols_]

    def get_feature_names_out(self, *_):
        return np.asarray(self.cols_)


def variance(X, y):  # 不看标签的方差打分，给 SelectKBest 用
    return np.var(X, axis=0)


def single(omics, k):
    if omics == "metabolomics":
        return make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                             SimpleImputer(strategy="median"), VarianceThreshold(0.0), TopKVar(k), StandardScaler())
    if omics == "proteomics":
        return make_pipeline(MissingFilter(), SimpleImputer(strategy="median"), VarianceThreshold(0.0),
                             SelectKBest(variance, k=k), StandardScaler())
    raise ValueError(f"没有 {omics} 的预处理配方")


def make_pre(omics, k, fluid, fluids):
    if fluid != "joint":
        return single(omics, k).set_output(transform="pandas")
    return ColumnTransformer([(f, single(omics, k), make_column_selector(f"^{f}__")) for f in fluids],
                             verbose_feature_names_out=False).set_output(transform="pandas")
