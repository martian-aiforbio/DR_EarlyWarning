"""
数据根目录、标准数据目录和几个小工具，data_processing 与 benchmarks 共用。
数据根目录 = 环境变量 PMW_DATA_ROOT；未设置时为仓库所在文件夹的上一级。
  <数据根目录>/processed/<队列>/   data_processing 的输出（标准数据 + 冻结的 split）
  <数据根目录>/results/            benchmarks 的输出
"""
import hashlib, json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("PMW_DATA_ROOT", REPO.parent))
PROCESSED = DATA_ROOT / "processed"
RESULTS = DATA_ROOT / "results"
SEED = 42


def die(msg):
    sys.exit(f"[停止] {msg}")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def file_sha(path):
    return sha(Path(path).read_bytes())


def cohort_hash(manifest):  # 只看 patient_id 和 label，与冻结 split 时的算法一致
    return sha(manifest[["patient_id", "label"]].to_csv(index=False).encode())


def cohort_dir(cohort):
    return PROCESSED / cohort


def write_cohort_info(info):
    d = cohort_dir(info["cohort"])
    d.mkdir(parents=True, exist_ok=True)
    (d / "cohort.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return d
