"""
蛋白组 118 人队列：临床表 131 人 -> 纳排 121 人（RVO / 病史有 DR / 术前抗 VEGF）-> 血浆 QC 118 人（>半数 panel Warning 剔除）。
人数与论文不符时停止，不自动补齐或删除。输出 manifest.csv、clinical.csv（年龄、性别）、exclusion_qc_log.csv 和 cohort.json。
用法：python -m data_processing.proteomics_dr118.build_cohort
"""
import numpy as np, pandas as pd

from data_processing.common import die, write_cohort_info
from data_processing.proteomics_dr118.raw import CLIN, INFO, MH, PLA, VIT, norm_id, read_npx


def build():
    c = pd.read_csv(CLIN, dtype=str)[["SubjectID", "SampleID_plasma", "SampleID_vh", "Group", "CM_VEGF", "Age", "Gender"]]
    c["SubjectID"] = norm_id(c.SubjectID)
    c["label"] = c.Group.map({"Non_DM": 0, "Non_DR": 1, "PDR": 2})
    if c.label.isna().any() or c[["SubjectID", "SampleID_plasma", "SampleID_vh"]].apply(pd.Series.duplicated).any().any():
        die("Group 取值异常，或 ID/样本号重复")
    mh = pd.read_csv(MH, dtype=str, usecols=["Subject", "MHTERM1_PT"]).dropna()
    mh["Subject"], pt = norm_id(mh.Subject), mh.MHTERM1_PT.str.lower()
    c["reason"] = np.select(
        [(c.label == 0) & c.SubjectID.isin(mh.Subject[pt == "retinal vein occlusion"]),
         (c.label == 1) & c.SubjectID.isin(mh.Subject[pt == "diabetic retinopathy"]),
         (c.label == 2) & (c.CM_VEGF == "Y")],
        ["non-DM: RVO", "non-DR: minimal retinopathy", "PDR: pre-op anti-VEGF"], "")
    _, _, warn = read_npx(PLA)
    vit_ids = read_npx(VIT)[0].index
    if not (c.SampleID_plasma.isin(warn.index).all() and c.SampleID_vh.isin(vit_ids).all()):
        die("有样本在 NPX 表中找不到")
    c["plasma_qc_fail"] = c.SampleID_plasma.map(warn) > 13 / 2
    c.loc[(c.reason == "") & c.plasma_qc_fail, "reason"] = "plasma QC fail"
    counts = c.groupby("reason").label.value_counts().to_dict()
    expect = {("non-DM: RVO", 0): 2, ("non-DR: minimal retinopathy", 1): 3, ("PDR: pre-op anti-VEGF", 2): 5,
              ("plasma QC fail", 1): 1, ("plasma QC fail", 2): 2, ("", 0): 48, ("", 1): 25, ("", 2): 45}
    if counts != expect:
        die(f"纳排/QC 人数与论文不符：{counts}；不自动补齐或删除")
    L = c[c.reason == ""].assign(patient_id=lambda d: "P" + d.SubjectID.str[-5:], age=lambda d: d.Age.astype(float),
                                 sex=lambda d: d.Gender.map({"Male": "M", "Female": "F"}))
    L = L.rename(columns={"SampleID_plasma": "plasma_sample", "SampleID_vh": "vitreous_sample"}).sort_values("patient_id")
    L = L.reset_index(drop=True)
    return (L[["patient_id", "label", "plasma_sample", "vitreous_sample"]], L[["patient_id", "age", "sex"]],
            c.drop(columns=["CM_VEGF", "Age", "Gender"]))


if __name__ == "__main__":
    m, clin, log = build()
    print(log[log.reason != ""][["SubjectID", "Group", "reason"]].to_string(index=False))
    d = write_cohort_info(INFO)
    m.to_csv(d / "manifest.csv", index=False)
    clin.to_csv(d / "clinical.csv", index=False)
    log.to_csv(d / "exclusion_qc_log.csv", index=False, encoding="utf-8-sig")
    print(f"纳入 {len(m)} 人 {m.label.value_counts().sort_index().tolist()} -> {d}")
