"""
Scans results/<model>/<cohort>/<fluid>/ and draws one test-set ROC + Precision-Recall figure per evaluated experiment;
also collects all test metrics into one table.
  binary: the second class (e.g. PDR) is positive, one curve per panel
  multiclass: one-vs-rest, one curve per class; the ROC title shows the macro OvR AUC
Reads only test_predictions.csv / test_performance.csv written by evaluate; nothing is retrained or re-evaluated.
Each <model>/<cohort>/<fluid> must have exactly one evaluated run.
Usage: python -m benchmarks.compare.plot_roc_pr_all
Output: results/figures/<model>_<experiment>_roc_pr.png and .pdf; results/summary_test_performance.csv
"""
import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, roc_auc_score

from data_processing.common import RESULTS, cohort_dir, die

OUT = RESULTS / "figures"
FLUID_TITLE = {"plasma": "Plasma only", "vitreous": "Vitreous only", "joint": "Plasma + Vitreous", "serum": "Serum"}
STYLE = {"non-DM": ("#2a78d6", "-"), "non-DR": ("#eb6834", "--"), "PDR": ("#1baf7a", ":"),
 "GW-C": ("#2a78d6", "-"), "GW-DR": ("#1baf7a", "-")}
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def evaluated_runs():
    for exp_dir in sorted(p for p in RESULTS.glob("*/*/*") if p.is_dir()):   # <model>/<cohort>/<fluid>
        runs = sorted(exp_dir.glob("run_*/test_predictions.csv"))
        if len(runs) > 1:
            die(f"{exp_dir} must have exactly 1 evaluated run, found {len(runs)}")
        if runs:
            yield runs[0].parent


def plot(run):
    sel = json.loads((run / "selected.json").read_text(encoding="utf-8"))
    info = json.loads((cohort_dir(sel["cohort"]) / "cohort.json").read_text(encoding="utf-8"))
    classes, exp = info["classes"], sel["experiment"]
    d = pd.read_csv(run / "test_predictions.csv", index_col="patient_id")
    if len(classes) == 2:                                     # binary: positive class only
        pos = classes[1]
        curves = {pos: (d.label.eq(1), d[f"prob_{pos}"])}
        auc_title = f"ROC (AUC = {roc_auc_score(d.label, d[f'prob_{pos}']):.2f})"
        name = lambda c, y: f"{pos} vs {classes[0]} (n = {y.sum()}/{len(y)})"
    else:                                                     # multiclass: each class vs rest
        curves = {c: (d.label.eq(k), d[f"prob_{c}"]) for k, c in enumerate(classes)}
        macro = roc_auc_score(d.label, d[[f"prob_{c}" for c in classes]], multi_class="ovr",
                              labels=list(range(len(classes))))
        auc_title = f"ROC (macro OvR AUC = {macro:.2f})"
        name = lambda c, y: f"{c} vs rest (n = {y.sum()})"

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 5))
    for i, (c, (y, p)) in enumerate(curves.items()):
        color, ls = STYLE[c] if len(curves) > 1 else (STYLE[c][0], "-")   # single curve: solid line
        line = dict(color=color, ls=ls, lw=2)
        RocCurveDisplay.from_predictions(y, p, ax=a1, name=name(c, y), curve_kwargs=line,
                                         plot_chance_level=(i == len(curves) - 1),
                                         chance_level_kw={"color": "#8a8a85", "lw": 1})
        PrecisionRecallDisplay.from_predictions(y, p, ax=a2, name=name(c, y), **line)
        a2.axhline(y.mean(), color=color, lw=1, ls=(0, (1, 3)), alpha=0.7)   # chance level = class prevalence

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
        die(f"no evaluated runs under {RESULTS}")
    pd.concat(perf).to_csv(RESULTS / "summary_test_performance.csv", index=False)
    print(f"Saved to {OUT}; summary: {RESULTS / 'summary_test_performance.csv'}")
