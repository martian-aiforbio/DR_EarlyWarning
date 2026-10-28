"""
所有 benchmark 模型共用的开发与评估流程。每个模型只需提供：
  grid：配置网格（必须含 k = 预处理保留的特征数）
  build(cfg, n_classes, seed, smoke)：返回未训练的模型，需有 fit(Xtr, ytr, Xva, yva) / predict_proba(X) / save(目录)
  load(目录)：读回 save 保存的模型
步骤：
  train：配置网格 × development 五折（预处理和模型都只在训练折 fit）-> 选配置（validation AUC 最高，平局取小 K）
  evaluate：模型冻结后一次性看 test，5 个折模型等权平均；smoke 运行和已评估过的 run 不评估
结果目录：<数据根目录>/results/<模型>/<队列>/<体液>/run_YYYYMMDD_HHMMSS/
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

FLUID_CODE = {"plasma": "P", "vitreous": "V", "joint": "PV"}


def experiment(info, fluid):  # 实验简称，如 M-P、P-PV
    return f"{info['short']}-{FLUID_CODE[fluid]}"


def prob_cols(classes):
    return [f"prob_{c}" for c in classes]


def check(cohort, fluid):
    X, s, info = load(cohort, fluid)
    print(f"{experiment(info, fluid)}：{len(X)} 人 {s.label.value_counts().sort_index().tolist()}（{info['classes']}）；"
          f"特征 {X.shape[1]}，缺失 {int(X.isna().sum().sum())}；split {s.subset.value_counts().to_dict()}")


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
            pre = make_pre(info["omics"], cfg["k"], fluid, info["fluids"]).fit(Xd[tr])   # 预处理只在训练折 fit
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
        print(f"cfg{ci} {cfg}  特征数 {Ztr.shape[1]}  五折 validation AUC = {np.mean(aucs):.3f}")
    res = pd.DataFrame(rows)
    res = res.assign(k_n=pd.to_numeric(res.k, errors="coerce").fillna(np.inf)).sort_values(
        ["mean_val_auc", "k_n"], ascending=[False, True], kind="stable").drop(columns="k_n")
    res.to_csv(run / "config_search.csv", index=False)
    best = int(res.cfg_id.iloc[0])                                      # 规则：AUC 最高，平局取小 K（all 视为最大）
    out = dev[["label", "subset", "validation_fold"]].join(oofs[best])
    out["pred"] = metrics.predict(out[pc].values)
    out.to_csv(run / "development_oof_predictions.csv")
    dm = metrics.evaluate(out.label.values.astype(int), out[pc].values, classes)
    pd.DataFrame([dm | {"note": "internal development OOF, not independent evidence"}]).to_csv(
        run / "development_metrics.csv", index=False)
    sel = dict(model=model, cohort=cohort, fluid=fluid, experiment=experiment(info, fluid), cfg_id=best,
               cfg=grid[best], smoke=smoke, inputs=input_hashes(cohort, fluid, info))
    (run / "selected.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    print(f"选中 cfg{best}；development OOF AUC = {metrics.selection_auc(out.label.values, out[pc].values):.3f}"
          f"（内部开发结果）\n运行目录：{run}")


def evaluate(run, load_model):
    run = Path(run)
    sel = json.loads((run / "selected.json").read_text(encoding="utf-8"))
    if sel["smoke"] or (run / "test_predictions.csv").exists():
        die("smoke 运行不评估；或该 run 已评估过，不覆盖")
    X, s, info = load(sel["cohort"], sel["fluid"])
    if input_hashes(sel["cohort"], sel["fluid"], info) != sel["inputs"]:
        die("输入数据或 split 在训练之后被改动过")
    classes, pc = info["classes"], prob_cols(info["classes"])
    te = s[s.subset == "test"]
    mem = []
    for f in range(1, 6):                                               # 5 个折模型 = ensemble
        d = run / f"cfg{sel['cfg_id']}/fold{f}"
        P = load_model(d).predict_proba(joblib.load(d / "preprocess.joblib").transform(X.loc[te.index]))
        mem.append(pd.DataFrame(P, index=te.index, columns=pc).assign(member=f"fold{f}"))
    mem = pd.concat(mem)
    mem.join(te.label).to_csv(run / "test_member_probabilities.csv")
    P = mem.groupby(level=0)[pc].mean().loc[te.index].values           # 5 个成员等权平均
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
    ap.add_argument("--cohort", help="processed/ 下的队列名，如 metabolomics_dr69、proteomics_dr118")
    ap.add_argument("--fluid", choices=FLUIDS)
    ap.add_argument("--smoke", action="store_true", help="只跑第 1 组配置的小规模流程检查")
    ap.add_argument("--run", help="evaluate 用：train 输出的运行目录")
    a = ap.parse_args()
    if a.step == "evaluate":
        if not a.run:
            ap.error("evaluate 需要 --run")
        return evaluate(a.run, load_model)
    if not (a.cohort and a.fluid):
        ap.error("check / train 需要 --cohort 和 --fluid")
    check(a.cohort, a.fluid) if a.step == "check" else train(model, grid, build, a.cohort, a.fluid, a.smoke)
