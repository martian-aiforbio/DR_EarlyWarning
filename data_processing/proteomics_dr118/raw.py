"""
蛋白组 118 人队列（non-DM / non-DR / PDR）：原始文件位置和读取函数。
  matrix data/clinical_data 疾病分组(1).csv：分组、样本号、CM_VEGF（术前抗 VEGF）、年龄、性别
  Medical History (1).csv：既往病史（RVO、糖尿病视网膜病变），用于纳排
  matrix data/Plasma_proteomics.xlsx、Vitreous_proteomics.xlsx：Olink「NPX Data」页（已是 log2）
"""
import pandas as pd

from data_processing.common import DATA_ROOT, die

RAW = DATA_ROOT / "proteomics_data"
CLIN, MH = RAW / "matrix data/clinical_data 疾病分组(1).csv", RAW / "Medical History (1).csv"
PLA, VIT = RAW / "matrix data/Plasma_proteomics.xlsx", RAW / "matrix data/Vitreous_proteomics.xlsx"
INFO = dict(cohort="proteomics_dr118", omics="proteomics", short="P",
            classes=["non-DM", "non-DR", "PDR"], fluids=["plasma", "vitreous"])


def norm_id(s):  # 1001.0001 -> 1001.00010（原表末尾 0 被 Excel 吃掉）
    p = s.astype(str).str.strip().str.split(".", n=1, expand=True)
    return p[0] + "." + p[1].str.ljust(5, "0")


def read_npx(path):
    """NPX Data 页：第 3-6 行 Panel/Assay/Uniprot ID/OlinkID；样本行到第一个空行；只取 OID 开头的列为特征。
    返回 特征矩阵（行 = 样本号）、蛋白字典、每个样本的 QC Warning panel 数。"""
    df = pd.read_excel(path, sheet_name="NPX Data", header=None)
    if df.iloc[2:6, 0].tolist() != ["Panel", "Assay", "Uniprot ID", "OlinkID"]:
        die(f"{path.name} 表头结构与预期不符")
    head = df.iloc[2:6, 1:].T.set_axis(["panel", "assay", "uniprot", "olink_id"], axis=1)
    feat = head.index[head.olink_id.astype(str).str.startswith("OID")]
    end = df.index[(df.index > 6) & df[0].isna()][0]
    body = df.iloc[7:end].set_index(0)
    X = body[feat].apply(pd.to_numeric, errors="coerce").set_axis(head.loc[feat, "olink_id"], axis=1)
    n_warn = (body[head.index[head.assay == "QC Warning"]] == "Warning").sum(axis=1)
    return X, head.loc[feat].reset_index(drop=True), n_warn
