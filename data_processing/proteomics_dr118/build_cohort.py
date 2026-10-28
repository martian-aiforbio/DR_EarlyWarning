"""
Proteomics cohort, 118 patients: clinical table 131 -> exclusion 121 (RVO / history of DR / pre-op anti-VEGF)
-> plasma QC 118 (QC Warning in more than half of the panels). Stops if any count differs from the paper; never
pads or drops patients automatically. Writes manifest.csv, clinical.csv (age, sex), exclusion_qc_log.csv and cohort.json.
Usage: python -m data_processing.proteomics_dr118.build_cohort
"""
import numpy as np, pandas as pd

from data_processing.common import die, write_cohort_info
from data_processing.proteomics_dr118.raw import CLIN, INFO, MH, PLA, VIT, norm_id, read_npx


def build():
    c = pd.read_csv(CLIN, dtype=str)[["SubjectID", "SampleID_plasma", "SampleID_vh", "Group", "CM_VEGF", "Age", "Gender"]]
    c["SubjectID"] = norm_id(c.SubjectID)
    c["label"] = c.Group.map({"Non_DM": 0, "Non_DR": 1, "PDR": 2})
    if c.label.isna().any() or c[["SubjectID", "SampleID_plasma", "SampleID_vh"]].apply(pd.Series.duplicated).any().any():
        die("unexpected Group value, or duplicated subject / sample IDs")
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
        die("some samples are missing from the NPX tables")
    c["plasma_qc_fail"] = c.SampleID_plasma.map(warn) > 13 / 2
    c.loc[(c.reason == "") & c.plasma_qc_fail, "reason"] = "plasma QC fail"
    counts = c.groupby("reason").label.value_counts().to_dict()
    expect = {("non-DM: RVO", 0): 2, ("non-DR: minimal retinopathy", 1): 3, ("PDR: pre-op anti-VEGF", 2): 5,
              ("plasma QC fail", 1): 1, ("plasma QC fail", 2): 2, ("", 0): 48, ("", 1): 25, ("", 2): 45}
    if counts != expect:
        die(f"exclusion / QC counts differ from the paper: {counts}")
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
    print(f"Included {len(m)} patients {m.label.value_counts().sort_index().tolist()} -> {d}")
