"""
Metabolomics cohort, 69 patients: take plasma and vitreous metabolites for the patients in the manifest; write
features_<fluid>.csv (rows = patient_id, columns = metabolites) and feature_dictionary_<fluid>.csv.
Reshaping only: no log / imputation / selection (those are done inside the training folds).
Usage: python -m data_processing.metabolomics_dr69.build_features   (after build_cohort)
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
        X = X.loc[m[f"{fluid}_sample"]].set_axis(ids, axis=0)                 # select by sample ID, independent of row order
        if (X < 0).any().any():
            die(f"{fluid}: negative values found; data may already be transformed")
        X.to_csv(d / f"features_{fluid}.csv")
        fdict.to_csv(d / f"feature_dictionary_{fluid}.csv", index=False, encoding="utf-8-sig")
        print(f"{fluid}: {X.shape}, missing {int(X.isna().sum().sum())}, zeros {int((X == 0).sum().sum())}")
    print(f"Saved to {d}")
