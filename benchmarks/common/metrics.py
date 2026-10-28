"""
Evaluation metrics. P is an (n, n_classes) probability matrix, columns in the order of cohort.json classes.
  binary: the second class (e.g. PDR) is positive, threshold 0.5
  multiclass: argmax prediction, macro one-vs-rest AUC
"""
import numpy as np
from sklearn import metrics as M


def predict(P):
    return (P[:, 1] >= 0.5).astype(int) if P.shape[1] == 2 else P.argmax(1)


def selection_auc(y, P):  # used to select the configuration across the 5 folds
    return M.roc_auc_score(y, P[:, 1]) if P.shape[1] == 2 else \
        M.roc_auc_score(y, P, multi_class="ovr", labels=list(range(P.shape[1])))


def binary(y, P):
    p, yh = P[:, 1], predict(P)
    tn, fp, fn, tp = M.confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(n=len(y), roc_auc=M.roc_auc_score(y, p), average_precision=M.average_precision_score(y, p),
                balanced_accuracy=M.balanced_accuracy_score(y, yh), macro_f1=M.f1_score(y, yh, average="macro"),
                sensitivity=M.recall_score(y, yh), specificity=M.recall_score(y, yh, pos_label=0),
                brier=M.brier_score_loss(y, p), tn=tn, fp=fp, fn=fn, tp=tp)


def multiclass(y, P, classes):
    K = len(classes)
    yh, Y = predict(P), np.eye(K)[y]
    out = dict(n=len(y), macro_ovr_auc=M.roc_auc_score(y, P, multi_class="ovr", labels=list(range(K))),
               macro_f1=M.f1_score(y, yh, average="macro"), balanced_accuracy=M.balanced_accuracy_score(y, yh),
               brier_multiclass=((P - Y) ** 2).sum(1).mean())
    rec = M.recall_score(y, yh, labels=list(range(K)), average=None)
    for k, c in enumerate(classes):
        out |= {f"auc_{c}": M.roc_auc_score(Y[:, k], P[:, k]), f"ap_{c}": M.average_precision_score(Y[:, k], P[:, k]),
                f"recall_{c}": rec[k]}
    out["confusion_matrix"] = M.confusion_matrix(y, yh, labels=list(range(K))).tolist()
    return out


def evaluate(y, P, classes):
    return binary(y, P) if len(classes) == 2 else multiclass(y, P, classes)
