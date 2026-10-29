"""
Development and evaluation protocol shared by all benchmark models. Each model only provides:
  grid: configuration grid (must include k = number of features kept by preprocessing)
  build(cfg, n_classes, seed, smoke): an untrained model with fit(Xtr, ytr, Xva, yva) / predict_proba(X) / save(dir)
  load(dir): reloads a model written by save
Steps:
  train: configuration grid x 5 development folds (preprocessing and model fitted on the training part only)
         -> select a configuration (highest mean validation AUC; ties go to the smaller K)
  evaluate: after freezing, look at the test set once with the equal-weight mean of the 5 fold models;
            smoke runs and already evaluated runs are refused
Results: <data root>/results/<model>/<cohort>/<fluid>/run_YYYYMMDD_HHMMSS/
"""
import argparse, datetime, json
from pathlib import Path

import joblib, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import metrics as M

from benchmarks.common import metrics
from benchmarks.common.dataset import FLUIDS, input_hashes, load
from benchmarks.common.preprocess import make_pre
from data_processing.common import RESULTS, SEED, die

FLUID_CODE = {"plasma": "P", "vitreous": "V", "joint": "PV", "serum": "S"}


def experiment(info, fluid):  # short experiment name, e.g. M-P, P-PV
    return f"{info['short']}-{FLUID_CODE[fluid]}"


def prob_cols(classes):
    return [f"prob_{c}" for c in classes]


def check(cohort, fluid):
    X, s, info = load(cohort, fluid)
    print(f"{experiment(info, fluid)}: {len(X)} patients {s.label.value_counts().sort_index().tolist()} ({info['classes']}); "
          f"{X.shape[1]} features, {int(X.isna().sum().sum())} missing; split {s.subset.value_counts().to_dict()}")


def train(model, grid, build, cohort, fluid, smoke):
    X, s, info = load(cohort, fluid)
    classes, pc = info["classes"], prob_cols(info["classes"])
    dev = s[s.subset == "development"]
    Xd, yd, folds = X.loc[dev.index], dev.label.values.astype(np.int64), dev.validation_fold.values.astype(int)
    grid = grid[:1] if smoke else grid
    run = RESULTS / model / cohort / fluid / f"{'smoke' if smoke else 'run'}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    rows, oofs = [], {}
    for ci, cfg in enumerate(grid):
        oof, aucs = pd.DataFrame(index=dev.index, columns=pc, dtype=float), []
        for f in range(1, 6):
            tr, va, d = folds != f, folds == f, run / f"cfg{ci}/fold{f}"
            pre = make_pre(info.get("recipe", info["omics"]), cfg["k"], fluid, info["fluids"]).fit(Xd[tr])   # fitted on the training part only
            Ztr, Zva = pre.transform(Xd[tr]), pre.transform(Xd[va])
            est = build(cfg, len(classes), SEED + f, smoke).fit(Ztr, yd[tr], Zva, yd[va])
            oof.loc[dev.index[va]] = P = est.predict_proba(Zva)
            aucs.append(metrics.selection_auc(yd[va], P))
            d.mkdir(parents=True)
            joblib.dump(pre, d / "preprocess.joblib")
            est.save(d)
            pd.Series(Ztr.columns, name="feature").to_csv(d / "kept_features.csv", index=False)
        oof.to_csv(run / f"cfg{ci}/oof.csv")
        oofs[ci] = oof
        rows.append(dict(cfg_id=ci, **cfg, n_features=Ztr.shape[1], mean_val_auc=np.mean(aucs)))
        print(f"cfg{ci} {cfg}  {Ztr.shape[1]} features  mean 5-fold validation AUC = {np.mean(aucs):.3f}")
    res = pd.DataFrame(rows)
    res = res.assign(k_n=pd.to_numeric(res.k, errors="coerce").fillna(np.inf)).sort_values(
        ["mean_val_auc", "k_n"], ascending=[False, True], kind="stable").drop(columns="k_n")
    res.to_csv(run / "config_search.csv", index=False)
    best = int(res.cfg_id.iloc[0])                                      # highest AUC; ties go to the smaller K ("all" = largest)
    out = dev[["label", "subset", "validation_fold"]].join(oofs[best])
    out["pred"] = metrics.predict(out[pc].values)
    out.to_csv(run / "development_oof_predictions.csv")
    dm = metrics.evaluate(out.label.values.astype(int), out[pc].values, classes)
    pd.DataFrame([dm | {"note": "internal development OOF, not independent evidence"}]).to_csv(
        run / "development_metrics.csv", index=False)
    sel = dict(model=model, cohort=cohort, fluid=fluid, experiment=experiment(info, fluid), cfg_id=best,
               cfg=grid[best], smoke=smoke, inputs=input_hashes(cohort, fluid, info))
    (run / "selected.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    print(f"Selected cfg{best}; development OOF AUC = {metrics.selection_auc(out.label.values, out[pc].values):.3f}"
          f" (internal development result)\nRun folder: {run}")


def evaluate(run, load_model):
    run = Path(run)
    sel = json.loads((run / "selected.json").read_text(encoding="utf-8"))
    if sel["smoke"] or (run / "test_predictions.csv").exists():
        die("smoke runs are not evaluated, and an evaluated run is never overwritten")
    X, s, info = load(sel["cohort"], sel["fluid"])
    if input_hashes(sel["cohort"], sel["fluid"], info) != sel["inputs"]:
        die("input data or split changed after training")
    classes, pc = info["classes"], prob_cols(info["classes"])
    te = s[s.subset == "test"]
    mem = []
    for f in range(1, 6):
        d = run / f"cfg{sel['cfg_id']}/fold{f}"
        P = load_model(d).predict_proba(joblib.load(d / "preprocess.joblib").transform(X.loc[te.index]))
        mem.append(pd.DataFrame(P, index=te.index, columns=pc).assign(member=f"fold{f}"))
    mem = pd.concat(mem)
    mem.join(te.label).to_csv(run / "test_member_probabilities.csv")
    P = mem.groupby(level=0)[pc].mean().loc[te.index].values           # equal-weight mean of the 5 fold models
    y = te.label.values.astype(int)
    te.assign(**dict(zip(pc, P.T)), pred=metrics.predict(P), member="ensemble_mean_5").to_csv(run / "test_predictions.csv")
    pd.DataFrame([{"experiment": sel["experiment"], "model": sel["model"]} | metrics.evaluate(y, P, classes)]).to_csv(
        run / "test_performance.csv", index=False)
    if len(classes) == 2:
        fig, ax = plt.subplots(1, 3, figsize=(13, 4))
        M.RocCurveDisplay.from_predictions(y, P[:, 1], ax=ax[0])
        M.PrecisionRecallDisplay.from_predictions(y, P[:, 1], ax=ax[1])
    else:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for k, c in enumerate(classes):
            M.RocCurveDisplay.from_predictions(y == k, P[:, k], name=f"{c} vs rest", ax=ax[0])
    M.ConfusionMatrixDisplay.from_predictions(y, metrics.predict(P), labels=list(range(len(classes))),
                                              display_labels=classes, ax=ax[-1])
    fig.tight_layout(); fig.savefig(run / "test_plots.png", dpi=150)
    print(pd.read_csv(run / "test_performance.csv").T)


def cli(model, grid, build, load_model):
    ap = argparse.ArgumentParser(description=f"{model}: check / train / evaluate")
    ap.add_argument("step", choices=["check", "train", "evaluate"])
    ap.add_argument("--cohort", help="cohort name under processed/, e.g. metabolomics_dr69, proteomics_dr118")
    ap.add_argument("--fluid", choices=FLUIDS)
    ap.add_argument("--smoke", action="store_true", help="quick pipeline check with the first configuration only")
    ap.add_argument("--run", help="for evaluate: the run folder written by train")
    a = ap.parse_args()
    if a.step == "evaluate":
        if not a.run:
            ap.error("evaluate needs --run")
        return evaluate(a.run, load_model)
    if not (a.cohort and a.fluid):
        ap.error("check / train need --cohort and --fluid")
    check(a.cohort, a.fluid) if a.step == "check" else train(model, grid, build, a.cohort, a.fluid, a.smoke)
