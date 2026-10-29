"""
TabPFN benchmark entry point, shared by all 6 experiments; same commands as benchmarks.pmw.run:
  M-P / M-V / M-PV = --cohort metabolomics_dr69  --fluid plasma / vitreous / joint
  P-P / P-V / P-PV = --cohort proteomics_dr118   --fluid plasma / vitreous / joint
  python -m benchmarks.tabpfn.run check    --cohort metabolomics_dr69 --fluid plasma
  python -m benchmarks.tabpfn.run train    --cohort metabolomics_dr69 --fluid plasma --smoke   # quick pipeline check
  python -m benchmarks.tabpfn.run train    --cohort metabolomics_dr69 --fluid plasma           # 4 configurations x 5 folds
  python -m benchmarks.tabpfn.run evaluate --run <run folder written by train>                 # test set, once
"""
from sklearn.model_selection import ParameterGrid

from benchmarks.common import protocol
from benchmarks.tabpfn.model import TabPFN

GRID = list(ParameterGrid({"k": [32, 64, 128, "all"]}))   # same K candidates as PMW


def build(cfg, n_classes, seed, smoke):
    return TabPFN(seed)


if __name__ == "__main__":
    protocol.cli("tabpfn", GRID, build, TabPFN.load)