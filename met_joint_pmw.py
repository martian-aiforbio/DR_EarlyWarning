"""
M-PV：代谢组 · 血浆 + 玻璃体联合输入 · PMW-inspired 二分类（0=non-DM, 1=PDR），直接读取原始 Excel。
与 M-P、M-V 共用同一份 split（同样的 69 人、14 test、55 development 及五折），本脚本不生成 split。
两种体液各自独立预处理和筛选 top-K（只在训练折 fit），再按「血浆在前、玻璃体在后」拼接，特征名加 plasma__/vitreous__ 前缀。
用法：python met_joint_pmw.py check | train [--smoke] | evaluate --run <运行目录>
"""
import argparse, copy, datetime, json, sys, os
from pathlib import Path

import joblib, numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn import metrics as M
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# ======================= 配置 =======================
ROOT = Path(os.environ.get("PMW_DATA_ROOT", Path(__file__).resolve().parent.parent))
PLA = ROOT / "metabolomics_data/血液代谢组学原始数据.xlsx"
VIT = ROOT / "metabolomics_data/玻璃体原始数据.xlsx"
SPLIT = ROOT / "pmw_biofluid_project/cohorts/metabolomics/split/split_assignments.csv"   # M-P/M-V/M-PV 共用
RUNS = ROOT / "pmw_biofluid_project/runs/M-PV"
SEED = 42
GRID = list(ParameterGrid({"k": [32, 64, 128, "all"], "lr": [1e-4, 1e-3], "dropout": [0.1, 0.3]}))   # 4×2×2 = 16 种
BATCH, EPOCHS, PATIENCE = 16, 200, 10
DEV = "cuda" if torch.cuda.is_available() else "cpu"
# ===================================================


def die(msg):
    sys.exit(f"[停止] {msg}")


def key(s):  # 统一样本号，如 Pla_130_20191213
    return s.astype(str).str.extract(r"((?:Pla|Vitreum)_\d+_\d+)")[0]


# ---------- 数据：按姓名配对 69 人（与 M-P/M-V 完全相同）+ 两种体液代谢物 ----------
def load_cohort():
    p = pd.read_excel(PLA, sheet_name="+临床信息", header=None).iloc[5:, [1, 3, 6, 7]]   # 样本号/姓名/姓名_核对/组别
    v = pd.read_excel(VIT, sheet_name="+临床信息", header=None).iloc[5:, [0, 2, 5, 6]]
    p.columns, v.columns = ["ps", "n1", "n2", "label"], ["vs", "n1", "n2", "label_v"]
    p, v = p.dropna(subset=["ps"]).assign(ps=lambda d: key(d.ps)), v.dropna(subset=["vs"]).assign(vs=lambda d: key(d.vs))
    names = lambda d, c, lab: d.melt([c, lab], ["n1", "n2"], value_name="name").dropna(subset=["name"])
    L = names(v, "vs", "label_v").merge(names(p, "ps", "label"), on="name")[["vs", "ps", "label_v", "label"]].drop_duplicates()
    if L.vs.duplicated().any() or L.ps.duplicated().any():
        die(f"姓名对应不唯一：\n{L[L.vs.duplicated(False) | L.ps.duplicated(False)]}")
    if (L.label != L.label_v).any():
        die("血浆与玻璃体组别冲突")
    L = L.assign(patient_id="M" + L.ps.str.extract(r"Pla_(\d+)")[0], label=L.label.astype(int))
    L = L.sort_values("patient_id").reset_index(drop=True)[["patient_id", "label", "ps", "vs"]]
    if len(L) != 69 or L.label.value_counts().to_dict() != {0: 21, 1: 48}:
        die(f"配对应为 69 人（21/48），实际 {len(L)} {L.label.value_counts().to_dict()}")
    return L


def read_block(path, sheet, first, sample_col, ids, m):
    """前 5 行为注释，first 列起为代谢物；按样本号取 69 人并换成 patient_id。"""
    df = pd.read_excel(path, sheet_name=sheet, header=None)
    X = df.iloc[5:, first:].apply(pd.to_numeric, errors="coerce")
    X.columns, X.index = "ID" + df.iloc[0, first:].astype(int).astype(str), key(df.iloc[5:, sample_col])
    return X[X.index.notna()].loc[ids].set_axis(m.patient_id, axis=0)


def load_features(m):
    Xp = read_block(PLA, "5-Group Label", 3, 0, m.ps, m)                     # 血浆原始峰面积（与 M-P 相同）
    Xv = read_block(VIT, "+临床信息", 30, 0, m.vs, m)                         # 玻璃体代谢物（与 M-V 相同）
    if not Xp.index.equals(Xv.index):
        die("血浆与玻璃体行不是同一批患者")
    X = pd.concat([Xp.add_prefix("plasma__"), Xv.add_prefix("vitreous__")], axis=1)   # 同一行 = 同一患者
    if (X < 0).any().any():
        die("发现负值，数据可能已变换")
    return X


# ---------- split：只读取 M-P 时冻结的同一份名单 ----------
def load_split(m):
    if not SPLIT.exists():
        die("未找到 split，请先用 M-P 脚本运行 split")
    s = pd.read_csv(SPLIT, index_col="patient_id")
    if not s.label.sort_index().equals(m.set_index("patient_id").label.sort_index()):
        die("split 与当前 69 人名单或标签不一致")
    return s


# ---------- 预处理（每折只在训练折 fit） ----------
class TopKVar(BaseEstimator, TransformerMixin):
    """按训练折方差保留 top-K（log 后、标准化前）；k="all" 或不足 K 时保留全部代谢物。"""
    def __init__(self, k=32): self.k = k
    def fit(self, X, y=None):
        self.cols_ = X.columns if self.k == "all" else X.var().nlargest(self.k).index; return self
    def transform(self, X): return X[self.cols_]
    def get_feature_names_out(self, *_): return np.asarray(self.cols_)


def make_pre(k):
    """每种体液各自：log1p -> 中位数填补 -> 去常数 -> 方差 top-K -> 标准化；再按血浆、玻璃体顺序拼接。"""
    one = lambda: make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                                SimpleImputer(strategy="median"), VarianceThreshold(0.0), TopKVar(k), StandardScaler())
    return ColumnTransformer([("plasma", one(), make_column_selector("^plasma__")),
                              ("vitreous", one(), make_column_selector("^vitreous__"))],
                             verbose_feature_names_out=False).set_output(transform="pandas")


# ---------- PMW-inspired 模型 ----------
class PMWNet(nn.Module):
    """每个代谢物 1 个 token：数值嵌入(32) + 特征身份 + 体液来源（0=血浆, 1=玻璃体）；
    1 层 4 头自注意力（只在同一患者的 token 之间，可跨体液）；均值池化 -> 256 维共享表示 + 残差 -> 分类 MLP。"""
    def __init__(self, n_feat, dropout, n_plasma, d=32, h=256):
        super().__init__()
        self.val, self.fid, self.src = nn.Linear(1, d), nn.Embedding(n_feat, d), nn.Embedding(2, d)
        self.register_buffer("srcs", torch.tensor([0] * n_plasma + [1] * (n_feat - n_plasma)))
        self.enc = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout, batch_first=True, norm_first=True)
        self.proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU())
        self.res = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, h))
        self.head = nn.Sequential(nn.LayerNorm(h), nn.Dropout(dropout), nn.Linear(h, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        h = self.val(x.unsqueeze(-1)) + self.fid.weight + self.src(self.srcs)
        z = self.proj(self.enc(h).mean(1))
        return self.head(z + self.res(z)).squeeze(-1)


def T(a):
    return torch.as_tensor(np.asarray(a, dtype=np.float32))


def fit_one(Xtr, ytr, Xva, yva, cfg, seed, epochs):
    torch.manual_seed(seed)
    n_plasma = int(Xtr.columns.str.startswith("plasma__").sum())
    net = PMWNet(Xtr.shape[1], cfg["dropout"], n_plasma).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    lossf = nn.BCEWithLogitsLoss(pos_weight=T((ytr == 0).sum() / (ytr == 1).sum()).to(DEV))   # 只用训练折估计
    dl = DataLoader(TensorDataset(T(Xtr), T(ytr)), BATCH, shuffle=True, generator=torch.Generator().manual_seed(seed))
    Xv, yv, best, wait, hist = T(Xva).to(DEV), T(yva).to(DEV), np.inf, 0, []
    for ep in range(epochs):
        net.train(); tl = []
        for xb, yb in dl:
            opt.zero_grad(); loss = lossf(net(xb.to(DEV)), yb.to(DEV)); loss.backward(); opt.step()
            tl.append(loss.item())
        with torch.no_grad():
            vl = lossf(net.eval()(Xv), yv).item()
        hist.append((ep, np.mean(tl), vl))
        if vl < best:
            best, wait, state = vl, 0, copy.deepcopy(net.state_dict())
        elif (wait := wait + 1) >= PATIENCE:                              # 早停只看 validation loss
            break
    net.load_state_dict(state)
    return net, pd.DataFrame(hist, columns=["epoch", "train_loss", "val_loss"])


@torch.no_grad()
def prob(net, X):
    return torch.sigmoid(net.eval()(T(X).to(DEV))).cpu().numpy()


def metrics(y, p):
    yh = (np.asarray(p) >= 0.5).astype(int)
    tn, fp, fn, tp = M.confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(n=len(y), roc_auc=M.roc_auc_score(y, p), average_precision=M.average_precision_score(y, p),
                balanced_accuracy=M.balanced_accuracy_score(y, yh), macro_f1=M.f1_score(y, yh, average="macro"),
                sensitivity=M.recall_score(y, yh), specificity=M.recall_score(y, yh, pos_label=0),
                brier=M.brier_score_loss(y, p), tn=tn, fp=fp, fn=fn, tp=tp)


# ---------- 训练：只用 development ----------
def train(m, X, smoke):
    s = load_split(m)
    dev = s[s.subset == "development"]
    Xd, yd, fd = X.loc[dev.index], dev.label.values, dev.validation_fold.values.astype(int)
    grid, epochs = (GRID[:1], 5) if smoke else (GRID, EPOCHS)
    run = RUNS / f"{'smoke' if smoke else 'run'}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    rows, oofs = [], {}
    for ci, cfg in enumerate(grid):
        oof, aucs = pd.Series(np.nan, index=dev.index), []
        for f in range(1, 6):
            tr, va, d = fd != f, fd == f, run / f"cfg{ci}/fold{f}"
            pre = make_pre(cfg["k"]).fit(Xd[tr])                          # 预处理只在训练折 fit
            Ztr, Zva = pre.transform(Xd[tr]), pre.transform(Xd[va])
            net, hist = fit_one(Ztr, yd[tr], Zva, yd[va], cfg, SEED + f, epochs)
            oof[va] = prob(net, Zva)
            aucs.append(M.roc_auc_score(yd[va], oof[va]))
            d.mkdir(parents=True)
            joblib.dump(pre, d / "preprocess.joblib")
            torch.save({"state": net.state_dict(), "n_feat": Ztr.shape[1], "cfg": cfg,
                        "n_plasma": int(Ztr.columns.str.startswith("plasma__").sum())}, d / "model.pt")
            hist.to_csv(d / "loss_history.csv", index=False)
        oofs[ci] = oof
        rows.append(dict(cfg_id=ci, **cfg, n_features=Ztr.shape[1], mean_val_auc=np.mean(aucs)))
        print(f"cfg{ci} {cfg}  特征数 {Ztr.shape[1]}  五折 validation AUC = {np.mean(aucs):.3f}")
    res = pd.DataFrame(rows)
    res = res.assign(k_n=pd.to_numeric(res.k, errors="coerce").fillna(np.inf)).sort_values(
        ["mean_val_auc", "k_n"], ascending=[False, True], kind="stable").drop(columns="k_n")
    res.to_csv(run / "config_search.csv", index=False)
    best = int(res.cfg_id.iloc[0])                                      # 规则：AUC 最高，平局取小 K（all 视为最大）
    out = dev.assign(prob_PDR=oofs[best], pred=(oofs[best] >= 0.5).astype(int))
    out.to_csv(run / "development_oof_predictions.csv")
    pd.DataFrame([metrics(out.label, out.prob_PDR) | {"note": "内部开发结果，不作为独立验证"}]).to_csv(
        run / "development_metrics.csv", index=False)
    (run / "selected.json").write_text(json.dumps({"cfg_id": best, "cfg": GRID[best], "smoke": smoke}))
    print(f"选中 cfg{best}；运行目录：{run}")


# ---------- 评估：模型冻结后一次性看 test ----------
def evaluate(m, X, run):
    run = Path(run)
    sel = json.loads((run / "selected.json").read_text())
    if sel["smoke"] or (run / "test_performance.csv").exists():
        die("smoke 运行不评估，或该 run 已评估过")
    te = load_split(m).query("subset == 'test'")
    mem = {}
    for f in range(1, 6):                                               # 5 个折模型 = ensemble
        d = run / f"cfg{sel['cfg_id']}/fold{f}"
        ck = torch.load(d / "model.pt", map_location=DEV)
        net = PMWNet(ck["n_feat"], ck["cfg"]["dropout"], ck["n_plasma"]).to(DEV); net.load_state_dict(ck["state"])
        mem[f"fold{f}"] = prob(net, joblib.load(d / "preprocess.joblib").transform(X.loc[te.index]))
    mem = pd.DataFrame(mem, index=te.index)
    mem.assign(label=te.label).to_csv(run / "test_member_probabilities.csv")
    p, y = mem.mean(axis=1).values, te.label.values                  # 5 个成员等权平均
    te.assign(prob_PDR=p, pred=(p >= 0.5).astype(int)).to_csv(run / "test_predictions.csv")
    pd.DataFrame([{"experiment": "M-PV"} | metrics(y, p)]).to_csv(run / "test_performance.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    M.RocCurveDisplay.from_predictions(y, p, ax=ax[0]); M.PrecisionRecallDisplay.from_predictions(y, p, ax=ax[1])
    M.ConfusionMatrixDisplay.from_predictions(y, (p >= 0.5).astype(int), display_labels=["non-DM", "PDR"], ax=ax[2])
    fig.tight_layout(); fig.savefig(run / "test_plots.png", dpi=150)
    print(pd.read_csv(run / "test_performance.csv").T)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["check", "train", "evaluate"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run")
    a = ap.parse_args()
    m = load_cohort()
    X = load_features(m)
    if a.step == "check":
        s = load_split(m)
        npl = X.columns.str.startswith("plasma__").sum()
        print(f"69 人配对完成；联合特征 {X.shape}（血浆 {npl} + 玻璃体 {X.shape[1] - npl}），缺失 {X.isna().sum().sum()}；"
              f"split：{s.subset.value_counts().to_dict()}；设备 {DEV}")
    elif a.step == "train":
        train(m, X, a.smoke)
    else:
        evaluate(m, X, a.run)