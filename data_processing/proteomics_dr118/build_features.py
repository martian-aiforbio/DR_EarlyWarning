"""
蛋白组 118 人队列：按 manifest 取出血浆、玻璃体 NPX，生成 features_<体液>.csv（行 = patient_id，列 = OlinkID）
和 feature_dictionary_<体液>.csv。NPX 已是 log2，不再变换；低于 LOD 的值保留原值。
用法：python -m data_processing.proteomics_dr118.build_features   （需先运行 build_cohort）
"""
import pandas as pd

from data_processing.common import cohort_dir
from data_processing.proteomics_dr118.raw import INFO, PLA, VIT, read_npx

if __name__ == "__main__":
    d = cohort_dir(INFO["cohort"])
    m = pd.read_csv(d / "manifest.csv", dtype={"patient_id": str})
    ids = pd.Index(m.patient_id, name="patient_id")
    for fluid, path in [("plasma", PLA), ("vitreous", VIT)]:
        X, fdict, _ = read_npx(path)
        X = X.loc[m[f"{fluid}_sample"]].set_axis(ids, axis=0)
        X.to_csv(d / f"features_{fluid}.csv")
        fdict.to_csv(d / f"feature_dictionary_{fluid}.csv", index=False)
        print(f"{fluid}: {X.shape}，缺失 {int(X.isna().sum().sum())}，负值 {int((X < 0).sum().sum())}")
    print(f"已保存到 {d}")
