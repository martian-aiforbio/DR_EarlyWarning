"""
P-PV：蛋白组 · 血浆 + 玻璃体联合输入 · PMW-inspired 三分类（0=non-DM, 1=non-DR, 2=PDR）
与 P-P、P-V 完全相同的 118 人、split、模型和 16 组配置。不同之处只有两点：
  1. 输入：同一患者的血浆和玻璃体 NPX 按行拼接，特征名加 plasma__ / vitreous__ 前缀；
  2. 预处理：两种体液各自独立做缺失过滤、填补、选 top-K、标准化（只在训练折 fit），再按「血浆在前、玻璃体在后」拼接。
     所以 K=64 时模型共有 64 + 64 = 128 个 token；体液来源编码区分血浆(0)和玻璃体(1)。
需要和 prot_plasma_pmw.py 放在同一文件夹；split 只读取，不生成。

用法：
  python prot_joint_pmw.py check
  python prot_joint_pmw.py train --smoke
  python prot_joint_pmw.py train
  python prot_joint_pmw.py evaluate --run <run目录>
"""
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
import prot_plasma_pmw as pp

single_pre = pp.make_pre                       # 单体液预处理（与 P-P / P-V 完全相同）


def load_features(m):
    Xp, fdict, _ = pp.read_npx(pp.PLA)
    Xv, _, _ = pp.read_npx(pp.VIT)
    ids = pd.Index(m.patient_id, name="patient_id")
    X = pd.concat([Xp.loc[m.plasma_sample].set_axis(ids).add_prefix("plasma__"),       # 同一行 = 同一患者
                   Xv.loc[m.vitreous_sample].set_axis(ids).add_prefix("vitreous__")], axis=1)
    return X, fdict


def make_pre(k):
    return ColumnTransformer([("plasma", single_pre(k), make_column_selector("^plasma__")),
                              ("vitreous", single_pre(k), make_column_selector("^vitreous__"))],
                             verbose_feature_names_out=False)


def n_plasma(pre):                              # 拼接后前多少个 token 来自血浆
    return int(pd.Index(pre.get_feature_names_out()).str.startswith("plasma__").sum())


pp.EXP, pp.RUN_ROOT = "P-PV", pp.ROOT / "pmw_biofluid_project/runs/P-PV"
pp.load_features, pp.make_pre, pp.n_plasma = load_features, make_pre, n_plasma

if __name__ == "__main__":
    pp.main(steps=("check", "train", "evaluate"))