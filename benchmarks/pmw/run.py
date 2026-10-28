"""
PMW benchmark entry point, shared by all 6 experiments: --cohort selects the cohort, --fluid the fluid.
  M-P / M-V / M-PV = --cohort metabolomics_dr69  --fluid plasma / vitreous / joint
  P-P / P-V / P-PV = --cohort proteomics_dr118   --fluid plasma / vitreous / joint
Usage (from the repo root):
  python -m benchmarks.pmw.run check    --cohort metabolomics_dr69 --fluid plasma
  python -m benchmarks.pmw.run train    --cohort metabolomics_dr69 --fluid plasma --smoke   # quick pipeline check
  python -m benchmarks.pmw.run train    --cohort metabolomics_dr69 --fluid plasma           # 16 configurations x 5 folds
  python -m benchmarks.pmw.run evaluate --run <run folder written by train>                 # test set, once, after freezing
"""
from sklearn.model_selection import ParameterGrid

from benchmarks.common import protocol
from benchmarks.pmw.model import EPOCHS, SMOKE_EPOCHS, PMW

GRID = list(ParameterGrid({"k": [32, 64, 128, "all"], "lr": [1e-4, 1e-3], "dropout": [0.1, 0.3]}))   # 4 x 2 x 2 = 16


def build(cfg, n_classes, seed, smoke):
    return PMW(cfg, n_classes, seed, SMOKE_EPOCHS if smoke else EPOCHS)


if __name__ == "__main__":
    protocol.cli("pmw", GRID, build, PMW.load)
