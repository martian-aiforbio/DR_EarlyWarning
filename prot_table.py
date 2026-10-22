"""
蛋白组 118 人基线特征表：Training(development) / Test × non-DM / non-DR / PDR
年龄、性别取自 clinical_data 疾病分组(1).csv（Age、Gender）。
用法：python prot_table.py   （需先运行过 prot_plasma_pmw.py split）
"""
import os
from pathlib import Path
import pandas as pd

ROOT = Path(os.environ.get("PMW_DATA_ROOT", Path(__file__).resolve().parent.parent))
CLIN = ROOT / "proteomics_data/matrix data/clinical_data 疾病分组(1).csv"
SPLIT = ROOT / "pmw_biofluid_project/cohorts/proteomics/split/split_assignments.csv"
OUT = ROOT / "pmw_biofluid_project/cohorts/proteomics/baseline_table.xlsx"

# patient_id = P + SubjectID 小数部分（补足 5 位，与建模代码一致）
clin = pd.read_csv(CLIN, dtype=str)[["SubjectID", "Age", "Gender"]]
clin.index = "P" + clin.SubjectID.str.split(".").str[1].str.ljust(5, "0")

d = pd.read_csv(SPLIT, index_col="patient_id").join(clin[["Age", "Gender"]], how="left")
if d[["Age", "Gender"]].isna().any().any():
    raise SystemExit(f"有人缺少年龄或性别：{d[d[['Age', 'Gender']].isna().any(axis=1)].index.tolist()}")
d["group"] = d.subset.map({"development": "Training", "test": "Test"}) + " " + \
             d.label.map({0: "non-DM", 1: "non-DR", 2: "PDR"})
d["Age"] = d.Age.astype(float)

table = d.groupby("group").agg(
    n=("Age", "size"),
    **{"年龄，中位数": ("Age", "median"),
       "年龄范围 (最小–最大)": ("Age", lambda a: f"{a.min():.0f}–{a.max():.0f}"),
       "男 / 女，n": ("Gender", lambda s: f"{(s == 'Male').sum()} / {(s == 'Female').sum()}")},
).T[[f"{s} {c}" for s in ["Training", "Test"] for c in ["non-DM", "non-DR", "PDR"]]]

print(table.to_string())
table.to_excel(OUT)
print(f"\n已保存：{OUT}")