"""
Proteomics cohort, 118 patients: take plasma and vitreous NPX for the patients in the manifest; write
features_<fluid>.csv (rows = patient_id, columns = OlinkID) and feature_dictionary_<fluid>.csv.
NPX is already log2 and is not transformed; values below LOD are kept as they are.
Usage: python -m data_processing.proteomics_dr118.build_features   (after build_cohort)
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
        print(f"{fluid}: {X.shape}, missing {int(X.isna().sum().sum())}, negative {int((X < 0).sum().sum())}")
    print(f"Saved to {d}")
