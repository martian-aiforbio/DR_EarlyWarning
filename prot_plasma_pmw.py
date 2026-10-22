"""
P-P：蛋白组 · 血浆单独 · PMW-inspired 三分类（0=non-DM, 1=non-DR, 2=PDR）
只读原始文件。PMW-inspired classification adaptation，不是原文严格复现。

队列：临床表 131 人 -> 纳排 121 人（RVO / 病史有 DR / 术前抗 VEGF）-> 血浆 QC 118 人（>半数 panel Warning 剔除）
NPX 已是 log2，不再变换；低于 LOD 的值保留原值（方案 A）。
K 候选：32 / 64 / 128 / "all"（全部蛋白），由五折 validation 选择；在查看任何 test 结果前预先设定。
P-P / P-V / P-PV 共用同一份 split（24 test / 94 development）。

用法（VSCode 终端，依赖：pip install torch pandas openpyxl scikit-learn joblib matplotlib）：
  python prot_plasma_pmw.py check            # 只检查队列和特征
  python prot_plasma_pmw.py split            # 冻结 split（只运行一次，已存在则拒绝覆盖）
  python prot_plasma_pmw.py train --smoke    # 小规模流程检查
  python prot_plasma_pmw.py train            # 16 配置 × 5 折，只用 development
  python prot_plasma_pmw.py evaluate --run <run目录>   # 模型冻结后一次性评估 test
"""
import argparse, copy, datetime, hashlib, json, sys, os
from pathlib import Path

import joblib, numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import metrics as M
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# ======================= 配置 =======================
ROOT = Path(os.environ.get("PMW_DATA_ROOT", Path(__file__).resolve().parent.parent))
PD_ = ROOT / "proteomics_data"
CLIN, MH = PD_ / "matrix data/clinical_data 疾病分组(1).csv", PD_ / "Medical History (1).csv"
PLA, VIT = PD_ / "matrix data/Plasma_proteomics.xlsx", PD_ / "matrix data/Vitreous_proteomics.xlsx"
SPLIT_DIR = ROOT / "pmw_biofluid_project/cohorts/proteomics/split"    # P-P / P-V / P-PV 共用
# 单体液设置：本文件为 P-P；prot_vitreous_pmw.py 导入本文件并改成 P-V
EXP, FEAT_XLSX, SAMPLE_COL = "P-P", PLA, "plasma_sample"
RUN_ROOT = ROOT / "pmw_biofluid_project/runs" / EXP
CLASSES = ["non-DM", "non-DR", "PDR"]
PCOLS = [f"prob_{c}" for c in CLASSES]
SEED, MAX_MISSING = 42, 0.2
GRID = list(ParameterGrid({"k": [32, 64, 128, "all"], "lr": [1e-4, 1e-3], "dropout": [0.1, 0.3]}))
BATCH, EPOCHS, PATIENCE = 16, 200, 10
DEV = "cuda" if torch.cuda.is_available() else "cpu"
# ===================================================


def die(msg):
    sys.exit(f"[停止] {msg}")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def norm_id(s):  # 1001.0001 -> 1001.00010（原表末尾 0 被 Excel 吃掉）
    p = s.astype(str).str.strip().str.split(".", n=1, expand=True)
    return p[0] + "." + p[1].str.ljust(5, "0")


def read_npx(path):
    """NPX Data 页：第 3-6 行 Panel/Assay/Uniprot ID/OlinkID；样本行到第一个空行；只取 OID 开头的列为特征。"""
    df = pd.read_excel(path, sheet_name="NPX Data", header=None)
    if df.iloc[2:6, 0].tolist() != ["Panel", "Assay", "Uniprot ID", "OlinkID"]:
        die(f"{path.name} 表头结构与预期不符")
    head = df.iloc[2:6, 1:].T.set_axis(["panel", "assay", "uniprot", "olink_id"], axis=1)
    feat = head.index[head.olink_id.astype(str).str.startswith("OID")]
    end = df.index[(df.index > 6) & df[0].isna()][0]
    body = df.iloc[7:end].set_index(0)
    X = body[feat].apply(pd.to_numeric, errors="coerce").set_axis(head.loc[feat, "olink_id"], axis=1)
    n_warn = (body[head.index[head.assay == "QC Warning"]] == "Warning").sum(axis=1)
    return X, head.loc[feat].reset_index(drop=True), n_warn


# ---------------- 118 人队列 ----------------
def load_cohort(verbose=False):
    c = pd.read_csv(CLIN, dtype=str)[["SubjectID", "SampleID_plasma", "SampleID_vh", "Group", "CM_VEGF"]]
    c["SubjectID"] = norm_id(c.SubjectID)
    c["label"] = c.Group.map({"Non_DM": 0, "Non_DR": 1, "PDR": 2})
    if c.label.isna().any() or c[["SubjectID", "SampleID_plasma", "SampleID_vh"]].apply(pd.Series.duplicated).any().any():
        die("Group 取值异常，或 ID/样本号重复")
    mh = pd.read_csv(MH, dtype=str, usecols=["Subject", "MHTERM1_PT"]).dropna()
    mh["Subject"], pt = norm_id(mh.Subject), mh.MHTERM1_PT.str.lower()
    c["reason"] = np.select(
        [(c.label == 0) & c.SubjectID.isin(mh.Subject[pt == "retinal vein occlusion"]),
         (c.label == 1) & c.SubjectID.isin(mh.Subject[pt == "diabetic retinopathy"]),
         (c.label == 2) & (c.CM_VEGF == "Y")],
        ["non-DM: RVO", "non-DR: minimal retinopathy", "PDR: pre-op anti-VEGF"], "")
    _, _, warn = read_npx(PLA)
    vit_ids = read_npx(VIT)[0].index
    if not (c.SampleID_plasma.isin(warn.index).all() and c.SampleID_vh.isin(vit_ids).all()):
        die("有样本在 NPX 表中找不到")
    c["plasma_qc_fail"] = c.SampleID_plasma.map(warn) > 13 / 2
    c.loc[(c.reason == "") & c.plasma_qc_fail, "reason"] = "plasma QC fail"
    counts = c.groupby("reason").label.value_counts().to_dict()
    expect = {("non-DM: RVO", 0): 2, ("non-DR: minimal retinopathy", 1): 3, ("PDR: pre-op anti-VEGF", 2): 5,
              ("plasma QC fail", 1): 1, ("plasma QC fail", 2): 2, ("", 0): 48, ("", 1): 25, ("", 2): 45}
    if counts != expect:
        die(f"纳排/QC 人数与论文不符：{counts}；不自动补齐或删除")
    if verbose:
        print(c[c.reason != ""][["SubjectID", "Group", "reason"]].to_string(index=False))
    L = c[c.reason == ""].assign(patient_id=lambda d: "P" + d.SubjectID.str[-5:])
    L = L.rename(columns={"SampleID_plasma": "plasma_sample", "SampleID_vh": "vitreous_sample"})
    return L.sort_values("patient_id")[["patient_id", "label", "plasma_sample", "vitreous_sample"]].reset_index(drop=True), c


def cohort_hash(m):
    return sha(m[["patient_id", "label"]].to_csv(index=False).encode())


def load_features(m):
    X, fdict, _ = read_npx(FEAT_XLSX)
    return X.loc[m[SAMPLE_COL]].set_axis(pd.Index(m.patient_id, name="patient_id")), fdict


# ---------------- split ----------------
def compute_split(m):
    dev, test = train_test_split(m.patient_id.values, test_size=0.2, stratify=m.label, random_state=SEED)
    s = m.set_index("patient_id")[["label"]].assign(subset="development", validation_fold=pd.NA)
    s.loc[test, "subset"] = "test"
    dev = np.sort(dev)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(dev, s.loc[dev, "label"]), 1):
        s.loc[dev[va], "validation_fold"] = f
    return s.astype({"validation_fold": "Int64"})


def make_split():
    if (SPLIT_DIR / "split_assignments.csv").exists():
        die("split 已存在，拒绝覆盖")
    m, c = load_cohort(verbose=True)
    s = compute_split(m)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    s.to_csv(SPLIT_DIR / "split_assignments.csv")
    m.to_csv(SPLIT_DIR / "patient_manifest.csv", index=False)
    c.drop(columns="CM_VEGF").to_csv(SPLIT_DIR / "exclusion_qc_log.csv", index=False, encoding="utf-8-sig")
    test = s.index[s.subset == "test"].sort_values()
    pd.Series(test, name="patient_id").to_csv(SPLIT_DIR / "test_ids.csv", index=False)
    meta = dict(seed=SEED, test_size=0.2, classes=CLASSES, n_dev=int((s.subset == "development").sum()),
                n_test=len(test), cohort_hash=cohort_hash(m), test_ids_hash=sha(",".join(test).encode()),
                created=datetime.datetime.now().isoformat())
    (SPLIT_DIR / "split_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"split 已冻结：dev={meta['n_dev']}, test={meta['n_test']} -> {SPLIT_DIR}")


def load_split(m, smoke=False):
    p = SPLIT_DIR / "split_assignments.csv"
    if not p.exists():
        if smoke:
            print("[smoke] split 未冻结，临时在内存生成（不保存）")
            return compute_split(m)
        die("未找到 split，请先运行 split")
    meta = json.loads((SPLIT_DIR / "split_metadata.json").read_text(encoding="utf-8"))
    if meta["cohort_hash"] != cohort_hash(m):
        die("队列与冻结的 split 不一致")
    return pd.read_csv(p, dtype={"patient_id": str}, index_col="patient_id").astype({"validation_fold": "Int64"})


# ---------------- 预处理（每折只在训练折 fit） ----------------
class MissingFilter(BaseEstimator, TransformerMixin):
    """剔除训练折缺失率 > 20% 的蛋白。"""
    def fit(self, X, y=None):
        self.cols_ = X.columns[X.isna().mean() <= MAX_MISSING]
        return self

    def transform(self, X):
        return X[self.cols_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.cols_)


def variance(X, y):  # 不看标签的方差打分，给 SelectKBest 用
    return np.var(X, axis=0)


def make_pre(k):
    return make_pipeline(MissingFilter(), SimpleImputer(strategy="median"), VarianceThreshold(0.0),
                         SelectKBest(variance, k=k), StandardScaler())


# ---------------- PMW-inspired 模型 ----------------
class PMWNet(nn.Module):
    """每个蛋白 1 个 token：数值嵌入(32) + 特征身份 + 体液来源；1 层 4 头自注意力（仅同一患者内）；
    均值池化 -> 256 维共享表示 + 残差 -> MLP 输出 3 个 logit。
    n_plasma=None 为单体液（只有 1 种来源）；联合输入时前 n_plasma 个 token 为血浆(0)，其余为玻璃体(1)。"""
    def __init__(self, n_feat, dropout, n_plasma=None, d=32, hidden=256):
        super().__init__()
        n_src = 1 if n_plasma is None else 2
        self.val, self.fid, self.src = nn.Linear(1, d), nn.Embedding(n_feat, d), nn.Embedding(n_src, d)
        self.register_buffer("ids", torch.arange(n_feat))
        self.register_buffer("srcs", (torch.arange(n_feat) >= (n_plasma or n_feat)).long(), persistent=False)
        self.enc = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout, batch_first=True, norm_first=True)
        self.proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU())
        self.res = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, 64), nn.GELU(),
                                  nn.Linear(64, 3))

    def forward(self, x):
        h = self.val(x.unsqueeze(-1)) + self.fid(self.ids) + self.src(self.srcs)   # 体液来源编码
        z = self.proj(self.enc(h).mean(1))
        return self.head(z + self.res(z))


def n_plasma(pre):  # 单体液返回 None；联合输入脚本会替换这个函数
    return None


def fit_net(Xtr, ytr, Xva, yva, cfg, seed, epochs, n_pl=None):
    torch.manual_seed(seed)
    net = PMWNet(Xtr.shape[1], cfg["dropout"], n_pl).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    w = torch.tensor(len(ytr) / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32, device=DEV)
    loss_f = nn.CrossEntropyLoss(weight=w)                     # 类别权重只来自当前训练折
    dl = DataLoader(TensorDataset(torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr)),
                    batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(seed))
    Xv, yv = torch.tensor(Xva, dtype=torch.float32, device=DEV), torch.tensor(yva, device=DEV)
    best, wait, hist = np.inf, 0, []
    for ep in range(epochs):
        net.train()
        for xb, yb in dl:
            opt.zero_grad(); loss_f(net(xb.to(DEV)), yb.to(DEV)).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = loss_f(net(Xv), yv).item()
        hist.append(vl)
        if vl < best:
            best, wait, state = vl, 0, copy.deepcopy(net.state_dict())
        elif (wait := wait + 1) >= PATIENCE:                   # early stopping
            break
    net.load_state_dict(state)
    return net, hist


@torch.no_grad()
def predict(net, X):
    net.eval()
    return torch.softmax(net(torch.tensor(X, dtype=torch.float32, device=DEV)), 1).cpu().numpy()


def metrics(y, P):
    yh, Y = P.argmax(1), np.eye(3)[y]
    out = dict(n=len(y), macro_ovr_auc=M.roc_auc_score(y, P, multi_class="ovr", labels=[0, 1, 2]),
               macro_f1=M.f1_score(y, yh, average="macro"), balanced_accuracy=M.balanced_accuracy_score(y, yh),
               brier_multiclass=((P - Y) ** 2).sum(1).mean())
    rec = M.recall_score(y, yh, labels=[0, 1, 2], average=None)
    for k, c in enumerate(CLASSES):
        out |= {f"auc_{c}": M.roc_auc_score(Y[:, k], P[:, k]), f"ap_{c}": M.average_precision_score(Y[:, k], P[:, k]),
                f"recall_{c}": rec[k]}
    out["confusion_matrix"] = M.confusion_matrix(y, yh, labels=[0, 1, 2]).tolist()
    return out


# ---------------- 各步骤 ----------------
def check():
    m, _ = load_cohort(verbose=True)
    X, fdict = load_features(m)
    print(f"{EXP}：配对 {len(m)} 人 {m.label.value_counts().sort_index().tolist()}；NPX {X.shape}，"
          f"缺失 {int(X.isna().sum().sum())}，负值 {int((X < 0).sum().sum())}；设备 {DEV}")


def train(smoke):
    m, _ = load_cohort(); X, fdict = load_features(m); s = load_split(m, smoke)
    dev = s[s.subset == "development"]
    Xd, yd, folds = X.loc[dev.index], dev.label.values.astype(np.int64), dev.validation_fold.values.astype(int)
    grid, epochs = (GRID[:1], 5) if smoke else (GRID, EPOCHS)
    run = RUN_ROOT / f"{'smoke' if smoke else 'run'}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    run.mkdir(parents=True)
    fdict.to_csv(run / "feature_dictionary.csv", index=False)
    rows = []
    for ci, cfg in enumerate(grid):
        oof, aucs = pd.DataFrame(index=dev.index, columns=PCOLS, dtype=float), []
        for f in range(1, 6):
            tr, va = folds != f, folds == f
            pre = make_pre(cfg["k"]).fit(Xd[tr])
            npl = n_plasma(pre)
            net, hist = fit_net(pre.transform(Xd[tr]), yd[tr], pre.transform(Xd[va]), yd[va], cfg, SEED + f, epochs, npl)
            oof.loc[dev.index[va]] = predict(net, pre.transform(Xd[va]))
            aucs.append(M.roc_auc_score(yd[va], oof.loc[dev.index[va]].values, multi_class="ovr", labels=[0, 1, 2]))
            d = run / f"cfg{ci}/fold{f}"; d.mkdir(parents=True)
            joblib.dump(pre, d / "preprocess.joblib")
            torch.save({"state": net.state_dict(), "n_feat": len(pre.get_feature_names_out()), "cfg": cfg,
                        "n_plasma": npl}, d / "model.pt")
            pd.DataFrame({"val_loss": hist}).to_csv(d / "loss_history.csv", index_label="epoch")
            pd.Series(pre.get_feature_names_out(), name="olink_id").to_csv(d / "kept_features.csv", index=False)
        oof.to_csv(run / f"cfg{ci}/oof.csv")
        rows.append(dict(cfg_id=ci, **cfg, mean_val_macro_auc=np.mean(aucs)))
        print(f"cfg{ci} {cfg}  五折 validation macro AUC = {np.mean(aucs):.3f}")
    res = pd.DataFrame(rows); res.to_csv(run / "config_search.csv", index=False)
    res["k_num"] = res.k.replace("all", np.inf).astype(float)        # "all" 视为最大的 K
    best = res.sort_values(["mean_val_macro_auc", "k_num"], ascending=[False, True], kind="stable").iloc[0]  # 平局取小 K
    out = dev[["label", "validation_fold"]].join(pd.read_csv(run / f"cfg{int(best.cfg_id)}/oof.csv", index_col=0))
    out["pred"] = out[PCOLS].values.argmax(1)
    out.to_csv(run / "development_oof_predictions.csv")
    dm = metrics(out.label.values.astype(int), out[PCOLS].values)
    pd.DataFrame([dm | {"note": "internal development OOF, not independent evidence"}]).to_csv(
        run / "development_metrics.csv", index=False)
    (run / "selected.json").write_text(json.dumps(dict(cfg_id=int(best.cfg_id), smoke=smoke,
                                                       input_sha256=sha(FEAT_XLSX.read_bytes()))), encoding="utf-8")
    print(f"选中 cfg{int(best.cfg_id)}；development OOF macro AUC = {dm['macro_ovr_auc']:.3f}（内部开发结果）\n运行目录：{run}")


def evaluate(run):
    run = Path(run)
    sel = json.loads((run / "selected.json").read_text(encoding="utf-8"))
    if sel["smoke"] or (run / "test_predictions.csv").exists():
        die("smoke 运行不评估；或该 run 已评估过，不覆盖")
    m, _ = load_cohort(); X, _ = load_features(m); s = load_split(m)
    te = s[s.subset == "test"]
    mem = []
    for f in range(1, 6):
        d = run / f"cfg{sel['cfg_id']}/fold{f}"
        ck = torch.load(d / "model.pt", map_location=DEV)
        net = PMWNet(ck["n_feat"], ck["cfg"]["dropout"], ck.get("n_plasma")).to(DEV); net.load_state_dict(ck["state"])
        P = predict(net, joblib.load(d / "preprocess.joblib").transform(X.loc[te.index]))
        mem.append(pd.DataFrame(P, index=te.index, columns=PCOLS).assign(member=f"fold{f}"))
    mem = pd.concat(mem); mem.join(te.label).to_csv(run / "test_member_probabilities.csv")
    P = mem.groupby(level=0)[PCOLS].mean().loc[te.index].values          # 5 个成员等权平均
    y = te.label.values.astype(int)
    te.assign(**dict(zip(PCOLS, P.T)), pred=P.argmax(1), member="ensemble_mean_5").to_csv(run / "test_predictions.csv")
    pd.DataFrame([{"experiment": EXP} | metrics(y, P)]).to_csv(run / "test_performance.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k, c in enumerate(CLASSES):
        M.RocCurveDisplay.from_predictions(y == k, P[:, k], name=f"{c} vs rest", ax=ax[0])
    M.ConfusionMatrixDisplay.from_predictions(y, P.argmax(1), labels=[0, 1, 2], display_labels=CLASSES, ax=ax[1])
    fig.tight_layout(); fig.savefig(run / "test_plots.png", dpi=150)
    print(pd.read_csv(run / "test_performance.csv").T)


def main(steps=("check", "split", "train", "evaluate")):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=steps)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run")
    a = ap.parse_args()
    {"check": check, "split": make_split, "train": lambda: train(a.smoke), "evaluate": lambda: evaluate(a.run)}[a.step]()


if __name__ == "__main__":
    main()