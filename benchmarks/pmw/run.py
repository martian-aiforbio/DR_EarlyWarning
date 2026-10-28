"""
PMW benchmark 入口。6 个实验共用：--cohort 选队列，--fluid 选体液（plasma / vitreous / joint）。
  M-P / M-V / M-PV = --cohort metabolomics_dr69  --fluid plasma / vitreous / joint
  P-P / P-V / P-PV = --cohort proteomics_dr118   --fluid plasma / vitreous / joint
用法（在仓库根目录）：
  python -m benchmarks.pmw.run check    --cohort metabolomics_dr69 --fluid plasma
  python -m benchmarks.pmw.run train    --cohort metabolomics_dr69 --fluid plasma --smoke   # 小规模流程检查
  python -m benchmarks.pmw.run train    --cohort metabolomics_dr69 --fluid plasma           # 16 配置 × 5 折
  python -m benchmarks.pmw.run evaluate --run <train 输出的运行目录>                          # 冻结后一次性评估 test
"""
from sklearn.model_selection import ParameterGrid

from benchmarks.common import protocol
from benchmarks.pmw.model import EPOCHS, SMOKE_EPOCHS, PMW

GRID = list(ParameterGrid({"k": [32, 64, 128, "all"], "lr": [1e-4, 1e-3], "dropout": [0.1, 0.3]}))   # 4×2×2 = 16 种


def build(cfg, n_classes, seed, smoke):
    return PMW(cfg, n_classes, seed, SMOKE_EPOCHS if smoke else EPOCHS)


if __name__ == "__main__":
    protocol.cli("pmw", GRID, build, PMW.load)
