"""
扫描 results/<模型>/<队列>/<体液>/，为每个已评估的实验画一张 test set 的 ROC + Precision-Recall 图，并汇总所有 test 指标。
  二分类：第 2 类（如 PDR）为阳性，每张子图 1 条曲线
  多分类：每类 one-vs-rest，每张子图 1 条曲线/类；ROC 标题为 macro OvR AUC
只读取 evaluate 生成的 test_predictions.csv / test_performance.csv，不重新训练或评估。
每个 <模型>/<队列>/<体液> 应有且只有 1 个已评估的 run。
用法：python -m benchmarks.compare.plot_roc_pr_all
输出：results/figures/<模型>_<实验>_roc_pr.png 和 .pdf；results/summary_test_performance.csv
"""
import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, roc_auc_score

from data_processing.common import RESULTS, cohort_dir, die

OUT = RESULTS / "figures"
FLUID_TITLE = {"plasma": "Plasma only", "vitreous": "Vitreous only", "joint": "Plasma + Vitreous"}
STYLE = {"non-DM": ("#2a78d6", "-"), "non-DR": ("#eb6834", "--"), "PDR": ("#1baf7a", ":")}
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def evaluated_runs():
    for exp_dir in sorted(p for p in RESULTS.glob("*/*/*") if p.is_dir()):   # <模型>/<队列>/<体液>
        runs = sorted(exp_dir.glob("run_*/test_predictions.csv"))
        if len(runs) > 1:
            die(f"{exp_dir} 应有且只有 1 个已评估的 run，实际找到 {len(runs)} 个")
        if runs:
            yield runs[0].parent


def plot(run):
    sel = json.loads((run / "selected.json").read_text(encoding="utf-8"))
    info = json.loads((cohort_dir(sel["cohort"]) / "cohort.json").read_text(encoding="utf-8"))
    classes, exp = info["classes"], sel["experiment"]
    d = pd.read_csv(run / "test_predictions.csv", index_col="patient_id")
    if len(classes) == 2:                                     # 二分类：只画阳性类
        pos = classes[1]
        curves = {pos: (d.label.eq(1), d[f"prob_{pos}"])}
        auc_title = f"ROC (AUC = {roc_auc_score(d.label, d[f'prob_{pos}']):.2f})"
        name = lambda c, y: f"{pos} vs {classes[0]} (n = {y.sum()}/{len(y)})"
    else:                                                     # 多分类：每类各对其余
        curves = {c: (d.label.eq(k), d[f"prob_{c}"]) for k, c in enumerate(classes)}
        macro = roc_auc_score(d.label, d[[f"prob_{c}" for c in classes]], multi_class="ovr",
                              labels=list(range(len(classes))))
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
    title = f"{sel['model'].upper()} · {info['omics'].capitalize()} · {FLUID_TITLE[sel['fluid']]}"
    fig.suptitle(f"{title} ({exp}), test set n = {len(d)}", fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{sel['model']}_{exp}_roc_pr.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{sel['model']} {exp}: {auc_title}")
    return pd.read_csv(run / "test_performance.csv").assign(run=run.name)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    perf = [plot(run) for run in evaluated_runs()]
    if not perf:
        die(f"{RESULTS} 下没有已评估的 run")
    pd.concat(perf).to_csv(RESULTS / "summary_test_performance.csv", index=False)
    print(f"已保存到：{OUT}；汇总：{RESULTS / 'summary_test_performance.csv'}")
