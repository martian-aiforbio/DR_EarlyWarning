"""
代谢组 69 人队列：按姓名配对血浆与玻璃体样本，生成 manifest.csv、clinical.csv（年龄、性别）和 cohort.json。
姓名只在内存中用于配对，不写入任何输出文件。
用法：python -m data_processing.metabolomics_dr69.build_cohort
"""
import pandas as pd

from data_processing.common import die, write_cohort_info
from data_processing.metabolomics_dr69.raw import INFO, PLA, VIT, key


def build():
    raw = pd.read_excel(PLA, sheet_name="+临床信息", header=None).iloc[5:]
    p = raw[[1, 3, 6, 7]]                                                    # 样本号/姓名/姓名_核对/组别
    v = pd.read_excel(VIT, sheet_name="+临床信息", header=None).iloc[5:, [0, 2, 5, 6]]
    p.columns, v.columns = ["ps", "n1", "n2", "label"], ["vs", "n1", "n2", "label_v"]
    p, v = p.dropna(subset=["ps"]).assign(ps=lambda d: key(d.ps)), v.dropna(subset=["vs"]).assign(vs=lambda d: key(d.vs))
    names = lambda d, c, lab: d.melt([c, lab], ["n1", "n2"], value_name="name").dropna(subset=["name"])
    L = names(v, "vs", "label_v").merge(names(p, "ps", "label"), on="name")[["vs", "ps", "label_v", "label"]].drop_duplicates()
    if L.vs.duplicated().any() or L.ps.duplicated().any():
        die(f"姓名对应不唯一：\n{L[L.vs.duplicated(False) | L.ps.duplicated(False)][['vs', 'ps']]}")
    if (L.label != L.label_v).any():
        die("血浆与玻璃体组别冲突")
    L = L.assign(patient_id="M" + L.ps.str.extract(r"Pla_(\d+)")[0], label=L.label.astype(int))
    L = L.rename(columns={"ps": "plasma_sample", "vs": "vitreous_sample"})
    L = L.sort_values("patient_id").reset_index(drop=True)[["patient_id", "label", "plasma_sample", "vitreous_sample"]]
    if len(L) != 69 or L.label.value_counts().to_dict() != {0: 21, 1: 48}:
        die(f"配对应为 69 人（21/48），实际 {len(L)} {L.label.value_counts().to_dict()}")
    clin = raw[[1, 8, 9]].set_axis(["ps", "sex", "age"], axis=1).dropna(subset=["ps"])   # 第 9 列性别（1=男，2=女）、第 10 列年龄
    clin = L.merge(clin.assign(ps=key(clin.ps)), left_on="plasma_sample", right_on="ps", how="left", validate="1:1")
    clin = clin.assign(age=clin.age.astype(float), sex=clin.sex.map({1: "M", 2: "F"}))[["patient_id", "age", "sex"]]
    return L, clin


if __name__ == "__main__":
    m, clin = build()
    d = write_cohort_info(INFO)
    m.to_csv(d / "manifest.csv", index=False)
    clin.to_csv(d / "clinical.csv", index=False)
    print(f"69 人配对完成（non-DM 21 / PDR 48）-> {d}")
