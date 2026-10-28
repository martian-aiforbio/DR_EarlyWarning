"""
蛋白组 118 人基线特征表：Training(development) / Test × non-DM / non-DR / PDR
年龄、性别取自 clinical_data 疾病分组(1).csv（Age、Gender）。
用法：python -m data_processing.proteomics_dr118.baseline_table   （需先运行 make_split）
"""
import pandas as pd

from data_processing.common import cohort_dir, die
from data_processing.proteomics_dr118.raw import CLIN, INFO, norm_id

D = cohort_dir(INFO["cohort"])

# patient_id = P + SubjectID 小数部分（补足 5 位，与 build_cohort 一致）
clin = pd.read_csv(CLIN, dtype=str)[["SubjectID", "Age", "Gender"]]
clin.index = "P" + norm_id(clin.SubjectID).str[-5:]

d = pd.read_csv(D / "split/split_assignments.csv", index_col="patient_id").join(clin[["Age", "Gender"]], how="left")
if d[["Age", "Gender"]].isna().any().any():
    die(f"有人缺少年龄或性别：{d[d[['Age', 'Gender']].isna().any(axis=1)].index.tolist()}")
d["group"] = d.subset.map({"development": "Training", "test": "Test"}) + " " + d.label.map(dict(enumerate(INFO["classes"])))
d["Age"] = d.Age.astype(float)

table = d.groupby("group").agg(
    n=("Age", "size"),
    **{"年龄，中位数": ("Age", "median"),
       "年龄范围 (最小–最大)": ("Age", lambda a: f"{a.min():.0f}–{a.max():.0f}"),
       "男 / 女，n": ("Gender", lambda s: f"{(s == 'Male').sum()} / {(s == 'Female').sum()}")},
).T[[f"{s} {c}" for s in ["Training", "Test"] for c in INFO["classes"]]]

print(table.to_string())
table.to_excel(D / "baseline_table.xlsx")
print(f"\n已保存：{D / 'baseline_table.xlsx'}")
