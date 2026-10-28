"""
benchmarks 唯一的数据入口：读取 data_processing 生成的标准数据和冻结的 split，不碰原始文件。
fluid="joint" 时把各体液特征按 patient_id 对齐拼接（血浆在前、玻璃体在后），列名加 plasma__ / vitreous__ 前缀。
"""
import json

import pandas as pd

from data_processing.common import cohort_dir, cohort_hash, die, file_sha

FLUIDS = ("plasma", "vitreous", "joint")


def read_features(d, fluid):
    return pd.read_csv(d / f"features_{fluid}.csv", index_col="patient_id", dtype={"patient_id": str},
                       float_precision="round_trip")


def load(cohort, fluid):
    """返回 X（行 = patient_id）、split（label / subset / validation_fold）、cohort.json 信息。"""
    d = cohort_dir(cohort)
    if not (d / "cohort.json").exists():
        die(f"未找到 {d}，请先运行 data_processing 中该队列的脚本")
    info = json.loads((d / "cohort.json").read_text(encoding="utf-8"))
    m = pd.read_csv(d / "manifest.csv", dtype={"patient_id": str})
    if fluid == "joint":
        X = pd.concat([read_features(d, f).add_prefix(f"{f}__") for f in info["fluids"]], axis=1)   # 同一行 = 同一患者
    elif fluid in info["fluids"]:
        X = read_features(d, fluid)
    else:
        die(f"{cohort} 没有体液 {fluid}")
    if not X.index.equals(pd.Index(m.patient_id, name="patient_id")):
        die("特征表与 manifest 的患者不一致")
    meta = json.loads((d / "split/split_metadata.json").read_text(encoding="utf-8"))
    if meta["cohort_hash"] != cohort_hash(m):
        die("队列与冻结的 split 不一致")
    s = pd.read_csv(d / "split/split_assignments.csv", dtype={"patient_id": str}, index_col="patient_id")
    if not s.label.sort_index().equals(m.set_index("patient_id").label.sort_index()):
        die("split 与 manifest 的名单或标签不一致")
    return X, s.astype({"validation_fold": "Int64"}), info


def input_hashes(cohort, fluid, info):  # 记录本次运行用到的输入文件，便于追溯
    d = cohort_dir(cohort)
    files = [f"features_{f}.csv" for f in (info["fluids"] if fluid == "joint" else [fluid])]
    return {f: file_sha(d / f) for f in files + ["split/split_assignments.csv"]}
