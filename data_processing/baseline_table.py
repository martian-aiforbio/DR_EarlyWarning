"""
Baseline table: Training (development) / Test x each class; age (median, range) and number of males / females.
Age and sex come from clinical.csv written by build_cohort (sex: M / F).
Usage: python -m data_processing.baseline_table --cohort metabolomics_dr69   (after make_split)
"""
import argparse, json

import pandas as pd

from data_processing.common import cohort_dir, die


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    D = cohort_dir(ap.parse_args().cohort)
    classes = json.loads((D / "cohort.json").read_text(encoding="utf-8"))["classes"]
    clin = pd.read_csv(D / "clinical.csv", dtype={"patient_id": str}, index_col="patient_id")
    d = pd.read_csv(D / "split/split_assignments.csv", dtype={"patient_id": str}, index_col="patient_id").join(clin, how="left")
    if d[["sex", "age"]].isna().any().any():
        die(f"missing age or sex: {d[d[['sex', 'age']].isna().any(axis=1)].index.tolist()}")
    d["group"] = d.subset.map({"development": "Training", "test": "Test"}) + " " + d.label.map(dict(enumerate(classes)))

    table = d.groupby("group").agg(
        n=("age", "size"),
        **{"Age, median": ("age", "median"),
           "Age range (min–max)": ("age", lambda a: f"{a.min():.0f}–{a.max():.0f}"),
           "Male / Female, n": ("sex", lambda s: f"{(s == 'M').sum()} / {(s == 'F').sum()}")},
    ).T[[f"{s} {c}" for s in ["Training", "Test"] for c in classes]]

    print(table.to_string())
    table.to_excel(D / "baseline_table.xlsx")
    print(f"\nSaved: {D / 'baseline_table.xlsx'}")


if __name__ == "__main__":
    main()
