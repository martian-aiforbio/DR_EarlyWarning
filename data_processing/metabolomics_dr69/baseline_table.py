"""
代谢组 69 人基线特征表：Training(development) / Test × non-DM / PDR
年龄、性别取自血浆原始 Excel 的「+临床信息」页（性别编码：1=男，2=女）。
用法：python -m data_processing.metabolomics_dr69.baseline_table   （需先运行 make_split）
"""
import pandas as pd

from data_processing.common import cohort_dir, die
from data_processing.metabolomics_dr69.raw import INFO, PLA

D = cohort_dir(INFO["cohort"])

# 临床信息：第 2 列样本号、第 9 列性别、第 10 列年龄；patient_id = M + 血浆编号
clin = pd.read_excel(PLA, sheet_name="+临床信息", header=None).iloc[5:, [1, 8, 9]].dropna(subset=[1])
clin.columns = ["sample", "sex", "age"]
clin.index = "M" + clin["sample"].str.extract(r"Pla_(\d+)")[0]

d = pd.read_csv(D / "split/split_assignments.csv", index_col="patient_id").join(clin[["sex", "age"]], how="left")
if d[["sex", "age"]].isna().any().any():
    die(f"有人缺少年龄或性别：{d[d[['sex', 'age']].isna().any(axis=1)].index.tolist()}")
d["group"] = d.subset.map({"development": "Training", "test": "Test"}) + " " + d.label.map(dict(enumerate(INFO["classes"])))
d["age"] = d.age.astype(float)

table = d.groupby("group").agg(
    n=("age", "size"),
    **{"年龄，中位数": ("age", "median"),
       "年龄范围 (最小–最大)": ("age", lambda a: f"{a.min():.0f}–{a.max():.0f}"),
       "男 / 女，n": ("sex", lambda s: f"{(s == 1).sum()} / {(s == 2).sum()}")},
).T[["Training non-DM", "Training PDR", "Test non-DM", "Test PDR"]]

print(table.to_string())
table.to_excel(D / "baseline_table.xlsx")
print(f"\n已保存：{D / 'baseline_table.xlsx'}")
