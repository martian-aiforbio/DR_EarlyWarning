"""
代谢组 69 人队列：按 manifest 取出血浆、玻璃体代谢物，生成 features_<体液>.csv（行 = patient_id，列 = 代谢物）
和 feature_dictionary_<体液>.csv。只整理格式，不做 log / 填补 / 筛选（这些在训练折内做）。
用法：python -m data_processing.metabolomics_dr69.build_features   （需先运行 build_cohort）
"""
import pandas as pd

from data_processing.common import cohort_dir, die
from data_processing.metabolomics_dr69.raw import INFO, read_plasma, read_vitreous

if __name__ == "__main__":
    d = cohort_dir(INFO["cohort"])
    m = pd.read_csv(d / "manifest.csv", dtype={"patient_id": str})
    ids = pd.Index(m.patient_id, name="patient_id")
    for fluid, reader in [("plasma", read_plasma), ("vitreous", read_vitreous)]:
        X, fdict = reader()
        X = X.loc[m[f"{fluid}_sample"]].set_axis(ids, axis=0)                 # 按样本号取 69 人，与行序无关
        if (X < 0).any().any():
            die(f"{fluid} 发现负值，数据可能已变换")
        X.to_csv(d / f"features_{fluid}.csv")
        fdict.to_csv(d / f"feature_dictionary_{fluid}.csv", index=False, encoding="utf-8-sig")
        print(f"{fluid}: {X.shape}，缺失 {int(X.isna().sum().sum())}，零值 {int((X == 0).sum().sum())}")
    print(f"已保存到 {d}")
