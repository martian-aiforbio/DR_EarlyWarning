"""
P-V：蛋白组 · 玻璃体单独 · PMW-inspired 三分类（0=non-DM, 1=non-DR, 2=PDR）
与 P-P 完全相同的 118 人、split（24 test / 94 dev）、预处理、模型和 16 组配置，只把输入换成玻璃体 NPX。
需要和 prot_plasma_pmw.py 放在同一文件夹；split 只由 prot_plasma_pmw.py 生成，本脚本只读取。

用法：
  python prot_vitreous_pmw.py check
  python prot_vitreous_pmw.py train --smoke
  python prot_vitreous_pmw.py train
  python prot_vitreous_pmw.py evaluate --run <run目录>
"""
import prot_plasma_pmw as pp

pp.EXP, pp.FEAT_XLSX, pp.SAMPLE_COL = "P-V", pp.VIT, "vitreous_sample"
pp.RUN_ROOT = pp.ROOT / "pmw_biofluid_project/runs/P-V"

if __name__ == "__main__":
    pp.main(steps=("check", "train", "evaluate"))