"""
Test-set figures for one evaluated run, in the style of the results slides: ROC, Precision-Recall and a confusion matrix
(count + row percentage). Binary: positive class only (threshold 0.5); multiclass: one-vs-rest curve per class, argmax.
Reads only test_predictions.csv / selected.json.
Usage: python -m benchmarks.compare.plot_test_figures --run <run folder>
Output: results/figures/<model>_<experiment>_roc.png / _pr.png / _confusion.png (+ .pdf)
"""
import argparse, json
from pathlib import Path

import matplotlib.pyplot as plt, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             balanced_accuracy_score, confusion_matrix)

from benchmarks.common.metrics import selection_auc
from benchmarks.compare.plot_roc_pr_all import STYLE
from data_processing.common import RESULTS, cohort_dir

TEAL = LinearSegmentedColormap.from_list("teal", ["#eef6f7", "#3a9aa5"])
plt.rcParams.update({"font.family": "Arial", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
run = Path(ap.parse_args().run)
sel = json.loads((run / "selected.json").read_text(encoding="utf-8"))
classes = json.loads((cohort_dir(sel["cohort"]) / "cohort.json").read_text(encoding="utf-8"))["classes"]
d = pd.read_csv(run / "test_predictions.csv")
y, yhat, K, P = d.label, d.pred, len(classes), d[[f"prob_{c}" for c in classes]].values
ks = [1] if K == 2 else range(K)                                 # binary: positive class only; multiclass: each class
name = lambda k: (f"{classes[1]} vs {classes[0]} (n = {y.sum()}/{len(y)})" if K == 2
                  else f"{classes[k]} vs rest (n = {y.eq(k).sum()})")
auc_title = f"ROC ({'AUC' if K == 2 else 'macro OvR AUC'} = {selection_auc(y, P):.2f})"
out = RESULTS / "figures" / f"{sel['model']}_{sel['experiment']}"
out.parent.mkdir(parents=True, exist_ok=True)


def save(fig, suffix, curve=True):
    if curve:                                                    # same look as the slides: grid, legend below
        ax = fig.axes[0]
        ax.grid(color="#e6e5e0", lw=0.6)
        ax.set(xlim=(-0.01, 1.01), aspect="equal")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=9, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}_{suffix}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


fig, ax = plt.subplots(figsize=(5, 5.4))                                     # ROC
for k in ks:
    RocCurveDisplay.from_predictions(y.eq(k), P[:, k], ax=ax, name=name(k), curve_kwargs=dict(color=STYLE[classes[k]][0], lw=2.5),
                                     plot_chance_level=(k == ks[-1]), chance_level_kw=dict(color="#8a8a85", lw=1.2))
ax.set(title=auc_title, xlabel="1 − Specificity (FPR)", ylabel="Sensitivity (TPR)")
save(fig, "roc")

fig, ax = plt.subplots(figsize=(5, 5.4))                                     # Precision-Recall
for k in ks:
    c = STYLE[classes[k]][0]
    PrecisionRecallDisplay.from_predictions(y.eq(k), P[:, k], ax=ax, name=name(k), curve_kwargs=dict(color=c, lw=2.5),
                                            plot_chance_level=True, chance_level_kw=dict(color=c, lw=1, ls=":"))
ax.set(title="Precision–Recall", xlabel="Recall", ylabel="Precision", ylim=(0, 1.05))
save(fig, "pr")

fig, ax = plt.subplots(figsize=(4.6 + 0.8 * (K - 2), 4.2 + 0.6 * (K - 2)))  # confusion matrix
cm = confusion_matrix(y, yhat, labels=range(K))
disp = ConfusionMatrixDisplay.from_predictions(y, yhat, labels=range(K), display_labels=classes, normalize="true",
                                               cmap=TEAL, colorbar=False, ax=ax, im_kw=dict(vmin=0, vmax=1))
for (i, j), t in pd.DataFrame(disp.text_).stack().items():
    t.set(text=f"{cm[i, j]}\n{cm[i, j] / cm[i].sum():.1%}", color="#17384a", fontweight="bold" if i == j else "normal")
ax.set(title=f"{sel['experiment']} · Balanced accuracy {balanced_accuracy_score(y, yhat):.3f}",
       xlabel="Predicted class", ylabel="True class")
save(fig, "confusion", curve=False)
print(f"Saved: {out}_roc / _pr / _confusion (.png, .pdf)")