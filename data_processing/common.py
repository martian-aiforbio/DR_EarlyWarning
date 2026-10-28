"""
Data root, standard data folders and small helpers shared by data_processing and benchmarks.
Data root = environment variable DR_DATA_ROOT; defaults to the parent folder of this repo.
  <data root>/processed/<cohort>/   written by data_processing (standard tables + frozen split)
  <data root>/results/              written by benchmarks
"""
import hashlib, json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DR_DATA_ROOT", REPO.parent))
PROCESSED = DATA_ROOT / "processed"
RESULTS = DATA_ROOT / "results"
SEED = 42


def die(msg):
    sys.exit(f"[STOP] {msg}")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def file_sha(path):
    return sha(Path(path).read_bytes())


def cohort_hash(manifest):  # patient_id + label only, same algorithm as when the splits were frozen
    return sha(manifest[["patient_id", "label"]].to_csv(index=False).encode())


def cohort_dir(cohort):
    return PROCESSED / cohort


def write_cohort_info(info):
    d = cohort_dir(info["cohort"])
    d.mkdir(parents=True, exist_ok=True)
    (d / "cohort.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return d
