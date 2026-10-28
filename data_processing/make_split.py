"""
冻结 split：分层抽 20% 作为 test，其余 development 再分层五折（validation_fold 1-5）。所有模型共用。
split 已存在时不覆盖，只按同样算法重算并核对是否一致。
用法：python -m data_processing.make_split --cohort metabolomics_dr69   （需先运行该队列的 build_cohort）
"""
import argparse, datetime, json, platform

import numpy as np, pandas as pd, sklearn
from sklearn.model_selection import StratifiedKFold, train_test_split

from data_processing.common import SEED, cohort_dir, cohort_hash, die, sha

TEST_SIZE = 0.2


def compute_split(m):
    m = m.sort_values("patient_id")
    dev, test = train_test_split(m.patient_id.values, test_size=TEST_SIZE, stratify=m.label, random_state=SEED)
    s = m.set_index("patient_id")[["label"]].assign(subset="development", validation_fold=pd.NA)
    s.loc[test, "subset"] = "test"
    dev = np.sort(dev)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(dev, s.loc[dev, "label"]), 1):
        s.loc[dev[va], "validation_fold"] = f
    return s.astype({"validation_fold": "Int64"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    d = cohort_dir(ap.parse_args().cohort)
    m = pd.read_csv(d / "manifest.csv", dtype={"patient_id": str})
    info = json.loads((d / "cohort.json").read_text(encoding="utf-8"))
    s, out = compute_split(m), d / "split"
    if (out / "split_assignments.csv").exists():
        old = pd.read_csv(out / "split_assignments.csv", dtype={"patient_id": str}, index_col="patient_id")
        same = old.sort_index().astype({"validation_fold": "Int64"}).equals(s.sort_index())
        if not same:
            die("split 已存在，且与按当前算法重算的结果不一致；不覆盖")
        print(f"split 已存在，与重算结果一致：{s.subset.value_counts().to_dict()}")
        return
    out.mkdir(parents=True)
    s.to_csv(out / "split_assignments.csv")
    test = s.index[s.subset == "test"].sort_values()
    pd.Series(test, name="patient_id").to_csv(out / "test_ids.csv", index=False)
    meta = dict(seed=SEED, test_size=TEST_SIZE, classes=info["classes"], n_total=len(s),
                n_dev=int((s.subset == "development").sum()), n_test=len(test), cohort_hash=cohort_hash(m),
                test_ids_hash=sha(",".join(test).encode()),
                algorithm="train_test_split(stratify, sorted patient_id) + StratifiedKFold(5, shuffle)",
                sklearn=sklearn.__version__, python=platform.python_version(),
                created=datetime.datetime.now().isoformat())
    (out / "split_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(s.groupby("subset").label.value_counts().unstack(), f"\nsplit 已冻结 -> {out}")


if __name__ == "__main__":
    main()
