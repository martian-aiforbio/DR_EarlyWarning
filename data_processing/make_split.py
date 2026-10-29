"""
Freeze the split: a stratified 20% test set; the remaining development set is split into 5 stratified folds
(validation_fold 1-5). Strata = label, or batch + label when manifest.csv has a "batch" column (multi-batch cohorts),
so that every batch and class is represented in the test set and in each fold. Shared by all models.
--test-from <cohort>: patients already in that cohort keep its development/test assignment; only the new patients
are split (stratified 20%). The folds are then recomputed over the whole development set.
An existing split is never overwritten: it is recomputed with the same algorithm and checked for equality.
Usage: python -m data_processing.make_split --cohort metabolomics_dr69   (after the cohort's build_cohort)
       python -m data_processing.make_split --cohort metabolomics_gwdr126 --test-from metabolomics_gwdr
"""
import argparse, datetime, json, platform

import numpy as np, pandas as pd, sklearn
from sklearn.model_selection import StratifiedKFold, train_test_split

from data_processing.common import SEED, cohort_dir, cohort_hash, die, sha

TEST_SIZE = 0.2


def strata(m):
    return m.batch.astype(str) + "|" + m.label.astype(str) if "batch" in m else m.label


def compute_split(m, old_test=None):
    m = m.sort_values("patient_id")
    new = m if old_test is None else m[~m.patient_id.isin(old_test.index)]
    _, test = train_test_split(new.patient_id.values, test_size=TEST_SIZE, stratify=strata(new), random_state=SEED)
    if old_test is not None:
        test = np.concatenate([test, old_test.index[old_test].values])
    dev = m.patient_id[~m.patient_id.isin(test)].values
    s = m.set_index("patient_id")[["label"]].assign(subset="development", validation_fold=pd.NA)
    s.loc[test, "subset"] = "test"
    dev = np.sort(dev)
    st = strata(m.set_index("patient_id").loc[dev])
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(dev, st), 1):
        s.loc[dev[va], "validation_fold"] = f
    return s.astype({"validation_fold": "Int64"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--test-from")
    a = ap.parse_args()
    d = cohort_dir(a.cohort)
    m = pd.read_csv(d / "manifest.csv", dtype={"patient_id": str})
    info = json.loads((d / "cohort.json").read_text(encoding="utf-8"))
    old_test = None
    if a.test_from:
        p = pd.read_csv(cohort_dir(a.test_from) / "split" / "split_assignments.csv", dtype={"patient_id": str},
                        index_col="patient_id")
        if not p.index.isin(m.patient_id).all():
            die(f"{a.test_from} has patients that are not in {a.cohort}")
        old_test = p.subset.eq("test")
    s, out = compute_split(m, old_test), d / "split"
    if (out / "split_assignments.csv").exists():
        old = pd.read_csv(out / "split_assignments.csv", dtype={"patient_id": str}, index_col="patient_id")
        same = old.sort_index().astype({"validation_fold": "Int64"}).equals(s.sort_index())
        if not same:
            die("split exists and differs from the recomputed split; not overwritten")
        print(f"split exists and matches the recomputed split: {s.subset.value_counts().to_dict()}")
        return
    out.mkdir(parents=True)
    s.to_csv(out / "split_assignments.csv")
    test = s.index[s.subset == "test"].sort_values()
    pd.Series(test, name="patient_id").to_csv(out / "test_ids.csv", index=False)
    meta = dict(seed=SEED, test_size=TEST_SIZE, classes=info["classes"], n_total=len(s),
                n_dev=int((s.subset == "development").sum()), n_test=len(test), cohort_hash=cohort_hash(m),
                test_ids_hash=sha(",".join(test).encode()),
                algorithm="train_test_split(stratify, sorted patient_id) + StratifiedKFold(5, shuffle)",
                strata="batch + label" if "batch" in m else "label", test_from=a.test_from,
                sklearn=sklearn.__version__, python=platform.python_version(),
                created=datetime.datetime.now().isoformat())
    (out / "split_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(s.groupby("subset").label.value_counts().unstack(), f"\nsplit frozen -> {out}")


if __name__ == "__main__":
    main()