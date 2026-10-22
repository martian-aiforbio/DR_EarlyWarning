"""
六个模型（M-P / M-V / M-PV / P-P / P-V / P-PV）各画一张 test set 的 ROC + Precision-Recall 图。
  代谢组：二分类，PDR 为阳性，每张子图 1 条曲线
  蛋白组：三分类，每类 one-vs-rest，每张子图 3 条曲线；ROC 标题为 macro OvR AUC
只读取各模型 evaluate 生成的 test_predictions.csv，不重新训练或评估；数值与 test_performance.csv 一致。
用法：python plot_roc_pr_all.py
输出：pmw_biofluid_project/figures/<实验名>_roc_pr.png 和 .pdf，共 6 组
"""
import os
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, roc_auc_score

ROOT = Path(os.environ.get("PMW_DATA_ROOT", Path(__file__).resolve().parent.parent)) / "pmw_biofluid_project"
OUT = ROOT / "figures"
EXPS = {"M-P": "Metabolomics · Plasma only", "M-V": "Metabolomics · Vitreous only",
        "M-PV": "Metabolomics · Plasma + Vitreous", "P-P": "Proteomics · Plasma only",
        "P-V": "Proteomics · Vitreous only", "P-PV": "Proteomics · Plasma + Vitreous"}
STYLE = {"non-DM": ("#2a78d6", "-"), "non-DR": ("#eb6834", "--"), "PDR": ("#1baf7a", ":")}
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load(exp):
    runs = sorted((ROOT / "runs" / exp).glob("run_*/test_predictions.csv"))
    if len(runs) != 1:
        raise SystemExit(f"{exp} 应有且只有 1 个已评估的 run，实际找到 {len(runs)} 个")
    return pd.read_csv(runs[0], index_col="patient_id")


def plot(exp, title):
    d = load(exp)
    if exp.startswith("M"):                                   # 代谢组：只画 PDR（阳性类）
        curves = {"PDR": (d.label.eq(1), d.prob_PDR)}
        auc_title = f"ROC (AUC = {roc_auc_score(d.label, d.prob_PDR):.2f})"
        name = lambda c, y: f"PDR vs non-DM (n = {y.sum()}/{len(y)})"
    else:                                                     # 蛋白组：三类各对其余
        classes = ["non-DM", "non-DR", "PDR"]
        curves = {c: (d.label.eq(k), d[f"prob_{c}"]) for k, c in enumerate(classes)}
        macro = roc_auc_score(d.label, d[[f"prob_{c}" for c in classes]], multi_class="ovr", labels=[0, 1, 2])
        auc_title = f"ROC (macro OvR AUC = {macro:.2f})"
        name = lambda c, y: f"{c} vs rest (n = {y.sum()})"

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 5))
    for i, (c, (y, p)) in enumerate(curves.items()):
        color, ls = STYLE[c] if len(curves) > 1 else (STYLE[c][0], "-")   # 单条曲线用实线
        line = dict(color=color, ls=ls, lw=2)
        RocCurveDisplay.from_predictions(y, p, ax=a1, name=name(c, y), curve_kwargs=line,
                                         plot_chance_level=(i == len(curves) - 1),
                                         chance_level_kw={"color": "#8a8a85", "lw": 1})
        PrecisionRecallDisplay.from_predictions(y, p, ax=a2, name=name(c, y), **line)
        a2.axhline(y.mean(), color=color, lw=1, ls=(0, (1, 3)), alpha=0.7)   # 该类随机水平 = 患病比例

    a1.set(title=auc_title, xlabel="1 − Specificity (FPR)", ylabel="Sensitivity (TPR)")
    a2.set(title="Precision–Recall", xlabel="Recall", ylabel="Precision", ylim=(0, 1.05))
    a2.text(1.0, 0.02, "Thin dotted line(s): chance level (= class prevalence)", ha="right", fontsize=8, color="#6b6a65")
    for ax in (a1, a2):
        ax.set(xlim=(-0.01, 1.01), aspect="equal")
        ax.grid(color="#e6e5e0", lw=0.6)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8, frameon=False)
    fig.suptitle(f"{title} ({exp}), test set n = {len(d)}", fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{exp}_roc_pr.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{exp}: {auc_title}")


OUT.mkdir(parents=True, exist_ok=True)
for exp, title in EXPS.items():
    plot(exp, title)
print(f"已保存到：{OUT}")