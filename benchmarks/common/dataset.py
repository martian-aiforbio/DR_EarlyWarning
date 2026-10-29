"""
Single data entry point for benchmarks: reads the standard tables and frozen split written by data_processing;
never touches raw files. With fluid="joint", the fluids are aligned by patient_id and concatenated
(plasma first, then vitreous) with plasma__ / vitreous__ column prefixes.
For multi-batch cohorts (manifest has a "batch" column), X gets a last column "batch" that the preprocessing recipe
uses for fold-wise batch correction and then drops (it is never a model feature).
"""
import json

import pandas as pd

from data_processing.common import cohort_dir, cohort_hash, die, file_sha

FLUIDS = ("plasma", "vitreous", "joint", "serum")


def read_features(d, fluid):
    return pd.read_csv(d / f"features_{fluid}.csv", index_col="patient_id", dtype={"patient_id": str},
                       float_precision="round_trip")


def load(cohort, fluid):
    """Returns X (rows = patient_id), split (label / subset / validation_fold) and the cohort.json info."""
    d = cohort_dir(cohort)
    if not (d / "cohort.json").exists():
        die(f"{d} not found; run the data_processing scripts for this cohort first")
    info = json.loads((d / "cohort.json").read_text(encoding="utf-8"))
    m = pd.read_csv(d / "manifest.csv", dtype={"patient_id": str})
    if fluid == "joint":
        X = pd.concat([read_features(d, f).add_prefix(f"{f}__") for f in info["fluids"]], axis=1)
    elif fluid in info["fluids"]:
        X = read_features(d, fluid)
    else:
        die(f"{cohort} has no fluid {fluid}")
    if not X.index.equals(pd.Index(m.patient_id, name="patient_id")):
        die("feature table and manifest have different patients")
    meta = json.loads((d / "split/split_metadata.json").read_text(encoding="utf-8"))
    if meta["cohort_hash"] != cohort_hash(m):
        die("cohort differs from the frozen split")
    s = pd.read_csv(d / "split/split_assignments.csv", dtype={"patient_id": str}, index_col="patient_id")
    if not s.label.sort_index().equals(m.set_index("patient_id").label.sort_index()):
        die("split and manifest differ in patients or labels")
    if "batch" in m:
        X = X.assign(batch=m.set_index("patient_id").loc[X.index, "batch"].values)
    return X, s.astype({"validation_fold": "Int64"}), info


def input_hashes(cohort, fluid, info):  # input files of a run, for traceability
    d = cohort_dir(cohort)
    files = [f"features_{f}.csv" for f in (info["fluids"] if fluid == "joint" else [fluid])]
    return {f: file_sha(d / f) for f in files + ["split/split_assignments.csv"]}