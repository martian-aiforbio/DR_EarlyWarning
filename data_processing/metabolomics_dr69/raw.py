"""
代谢组 69 人队列（non-DM vs PDR）：原始文件位置和读取函数。
  血液代谢组学原始数据.xlsx：「+临床信息」页（样本号/姓名/组别/性别/年龄），「5-Group Label」页（原始峰面积）
  玻璃体原始数据.xlsx：「+临床信息」页（样本号/姓名/组别 + 第 31 列起的代谢物，文件中仅有整队列归一化后的数据）
"""
import pandas as pd

from data_processing.common import DATA_ROOT, die

RAW = DATA_ROOT / "metabolomics_data"
PLA = RAW / "血液代谢组学原始数据.xlsx"
VIT = RAW / "玻璃体原始数据.xlsx"
INFO = dict(cohort="metabolomics_dr69", omics="metabolomics", short="M",
            classes=["non-DM", "PDR"], fluids=["plasma", "vitreous"])


def key(s):  # 统一样本号，如 Pla_130_20191213
    return s.astype(str).str.extract(r"((?:Pla|Vitreum)_\d+_\d+)")[0]


def read_block(path, sheet, first):
    """前 5 行为注释（ID / m/z / 保留时间 / 名称 / KEGG），first 列起为代谢物；行索引为样本号。"""
    df = pd.read_excel(path, sheet_name=sheet, header=None)
    ids = "ID" + df.iloc[0, first:].astype(int).astype(str)
    X = df.iloc[5:, first:].apply(pd.to_numeric, errors="coerce")
    X.columns, X.index = ids, key(df.iloc[5:, 0])
    fdict = df.iloc[:5, first:].T.set_axis(["id", "mz", "rt", "name", "kegg"], axis=1).assign(feature=ids)
    return X[X.index.notna()], fdict[["feature", "id", "mz", "rt", "name", "kegg"]].reset_index(drop=True)


def read_plasma():
    return read_block(PLA, "5-Group Label", 3)


def read_vitreous():
    head = pd.read_excel(VIT, sheet_name="+临床信息", header=None, nrows=5)
    if head.iloc[4, 30] != "C00009" or pd.notna(head.iloc[4, 29]):
        die("玻璃体 +临床信息 页代谢物起始列与预期不符")
    return read_block(VIT, "+临床信息", 30)
