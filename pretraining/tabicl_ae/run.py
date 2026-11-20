"""
Route A: frozen TabICL encoder + projection and decoder trained on our development data -> latent z for flow matching.
  python -m pretraining.tabicl_ae.run cv    --cohort metabolomics_dr69                 # 5 folds x latent {8,16,32}
  python -m pretraining.tabicl_ae.run final --cohort metabolomics_dr69 --latent 16 --cv-run <cv run folder>
  python -m pretraining.tabicl_ae.run final ... --method pca                               # same outputs, PCA latent
  --k: features kept per fluid (top-K variance, as in benchmarks); default all. Proteomics: run cv with --k 128 and --k all
cv:    per fold, preprocessing (benchmarks.common, fluid="joint") and the TabICL context use the training part only.
       Compares TabICL-AE with a real-data-only AE, PCA of the same latent size and the training mean.
final: preprocessing and TabICL context = whole development set; epochs = mean best epoch of the cv run for that
       latent; looks at the test set once; writes z_table.csv + decoder.pt for flow matching, from the TabICL-AE
       (--method tabicl_ae, default) or from PCA (--method pca); test_scores.csv always has all methods.
Scores: mse = mean of the plasma and vitreous reconstruction MSE (standardised units; "mean" = always predicting the
training mean, the floor any useful model must beat); mse_vitreous_from_plasma = vitreous reconstructed from plasma alone; probe_auc = logistic
regression on z (fitted on the training part).
Results: <data root>/results/tabicl_ae/<cohort>/cv_k<k>_<time>/ and final_<method>_k<k>_latent<l>_<time>/
"""
import argparse, datetime, json
from pathlib import Path

import numpy as np, pandas as pd, torch
from importlib.metadata import version
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from benchmarks.common.dataset import input_hashes, load
from benchmarks.common.metrics import selection_auc
from benchmarks.common.preprocess import make_pre
from data_processing.common import RESULTS, SEED, cohort_dir, die
from pretraining.tabicl_ae import encoder
from pretraining.tabicl_ae.model import decode, encode, fit, only

LATENTS = [8, 16, 32]


def prepare(X, info, k, tr, te, tab):
    """Fit preprocessing on rows tr; returns standardised features and TabICL embeddings (context = tr) for tr / te."""
    pre = make_pre(info.get("recipe", info["omics"]), k, "joint", info["fluids"]).fit(X.loc[tr])
    Ztr, Zte = pre.transform(X.loc[tr]), pre.transform(X.loc[te])
    cols = [[c for c in Ztr.columns if c.startswith(f"{f}__")] for f in info["fluids"]]
    H = np.hstack([encoder.embed(tab, Ztr[c].values, Zte[c].values) for c in cols])
    H = (H - H[:len(tr)].mean(0)) / (H[:len(tr)].std(0) + 1e-6)      # standardise embeddings with context statistics
    return pre, Ztr, Zte, H[:len(tr)], H[len(tr):], [len(c) for c in cols]


def recon(xh, x, p):  # reconstruction MSE in standardised units; p = number of plasma columns
    a, b = ((xh[:, :p] - x[:, :p]) ** 2).mean(), ((xh[:, p:] - x[:, p:]) ** 2).mean()
    return dict(mse=(a + b) / 2, mse_plasma=a, mse_vitreous=b)


def probe(ztr, ytr, zte, yte):
    lr = LogisticRegression(max_iter=5000, class_weight="balanced").fit(ztr, ytr)
    return selection_auc(yte, lr.predict_proba(zte))


def scores(m, htr, hte, xte, ytr, yte, in_dims, p):
    xc = decode(m, encode(m, only(hte, in_dims, "plasma")))         # vitreous from plasma alone
    return recon(decode(m, encode(m, hte)), xte, p) | dict(
        mse_vitreous_from_plasma=((xc[:, p:] - xte[:, p:]) ** 2).mean(),
        probe_auc=probe(encode(m, htr), ytr, encode(m, hte), yte))


def compare(Ztr, Zte, Htr, Hte, ytr, yte, out_dims, latent, epochs=None):
    """TabICL-AE, real-only AE, PCA and the training mean; with epochs=None the second set is validation (early stopping)."""
    xtr, xte, p, rows, models = Ztr.values, Zte.values, out_dims[0], [], {}
    for method, htr, hte, deep in [("tabicl_ae", Htr, Hte, False), ("real_only_ae", xtr, xte, True)]:
        in_dims = [Htr.shape[1] // 2] * 2 if method == "tabicl_ae" else out_dims
        kw = dict(val=(hte, xte)) if epochs is None else dict(epochs=epochs[method])
        m, ep = fit(htr, xtr, in_dims, out_dims, latent, deep, seed=SEED, **kw)
        models[method] = m
        rows.append(dict(method=method, latent=latent, best_epoch=ep) | scores(m, htr, hte, xte, ytr, yte, in_dims, p))
    pca = models["pca"] = PCA(latent, random_state=SEED).fit(xtr)
    rows.append(dict(method="pca", latent=latent) | recon(pca.inverse_transform(pca.transform(xte)), xte, p)
                | dict(probe_auc=probe(pca.transform(xtr), ytr, pca.transform(xte), yte)))
    rows.append(dict(method="mean", latent=latent) | recon(np.zeros_like(xte), xte, p))
    return rows, models


def cv(cohort, k):
    X, s, info = load(cohort, "joint")
    dev = s[s.subset == "development"]
    tab, rows = encoder.load_tabicl(), []
    run = RESULTS / "tabicl_ae" / cohort / f"cv_k{k}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    for f in range(1, 6):
        tr, va = dev.index[dev.validation_fold != f], dev.index[dev.validation_fold == f]
        _, Ztr, Zva, Htr, Hva, out_dims = prepare(X, info, k, tr, va, tab)
        for latent in LATENTS:
            r, _ = compare(Ztr, Zva, Htr, Hva, dev.label[tr].values, dev.label[va].values, out_dims, latent)
            rows += [x | dict(fold=f) for x in r]
        print(f"fold {f} done ({out_dims} features)")
    run.mkdir(parents=True)
    res = pd.DataFrame(rows)
    res.to_csv(run / "cv_folds.csv", index=False)
    summ = res.groupby(["method", "latent"]).mean(numeric_only=True).drop(columns="fold")
    summ.to_csv(run / "cv_summary.csv")
    print(summ.round(3).to_string(), f"\nRun folder: {run}")


def final(cohort, k, latent, cv_run, method):
    X, s, info = load(cohort, "joint")
    out = RESULTS / "tabicl_ae" / cohort
    if any(out.glob(f"final_{method}_k{k}_latent{latent}_*")):
        die(f"a final {method} run for k={k}, latent={latent} exists already; the test set is looked at once")
    cvr = pd.read_csv(cv_run / "cv_folds.csv")
    if cvr.latent.ne(latent).all():
        die(f"latent {latent} not in {cv_run}")
    epochs = cvr[cvr.latent == latent].dropna(subset="best_epoch").groupby("method").best_epoch.mean().round().astype(int).to_dict()
    dev, te = s.index[s.subset == "development"], s.index[s.subset == "test"]
    tab = encoder.load_tabicl()
    pre, Zd, Zt, Hd, Ht, out_dims = prepare(X, info, k, dev, te, tab)
    rows, models = compare(Zd, Zt, Hd, Ht, s.label[dev].values, s.label[te].values, out_dims, latent, epochs)
    run = out / f"final_{method}_k{k}_latent{latent}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    run.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(run / "test_scores.csv", index=False)
    m = models[method]
    z = m.transform(np.vstack([Zd.values, Zt.values])) if method == "pca" else encode(m, np.vstack([Hd, Ht]))
    mu, sd = z[:len(dev)].mean(0), z[:len(dev)].std(0)                # z standardised with development statistics
    zt = pd.DataFrame((z - mu) / sd, index=dev.append(te), columns=[f"z{i + 1}" for i in range(latent)])
    s.loc[zt.index, ["subset", "label"]].join(zt).to_csv(run / "z_table.csv")
    cols = Zd.columns
    dec = dict(components=torch.tensor(m.components_), pca_mean=torch.tensor(m.mean_)) if method == "pca" else \
        dict(cfg=m.cfg, state_dict=m.state_dict())
    torch.save(dict(method=method, out_dims=out_dims, z_mean=torch.tensor(mu), z_sd=torch.tensor(sd),
                    fluids=info["fluids"], classes=info["classes"], **dec,
                    features={f: [c.split("__", 1)[1] for c in cols if c.startswith(f"{f}__")] for f in info["fluids"]},
                    mean={f: pre.named_transformers_[f][-1].mean_ for f in info["fluids"]},
                    scale={f: pre.named_transformers_[f][-1].scale_ for f in info["fluids"]}), run / "decoder.pt")
    meta = dict(method=method, cohort=cohort, k=k, latent=latent, epochs=epochs, cv_run=str(cv_run), tabicl=version("tabicl"),
                checkpoint=encoder.CKPT, context="whole development set", labels_used_by_encoder=False,
                n_development=len(dev), n_test=len(te), inputs=input_hashes(cohort, "joint", info),
                test_ids_hash=json.loads((cohort_dir(cohort) / "split/split_metadata.json").read_text(encoding="utf-8"))["test_ids_hash"])
    (run / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).round(3).to_string(), f"\nRun folder: {run}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="TabICL encoder + decoder: cv / final")
    ap.add_argument("step", choices=["cv", "final"])
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--k", default="all", help='features kept per fluid by top-K variance, e.g. 128 or "all"')
    ap.add_argument("--latent", type=int, help="final: latent size chosen from cv_summary.csv")
    ap.add_argument("--cv-run", help="final: the cv run folder (its best epochs are reused)")
    ap.add_argument("--method", choices=["tabicl_ae", "pca"], default="tabicl_ae", help="final: which latent to export")
    a = ap.parse_args()
    k = a.k if a.k == "all" else int(a.k)
    if a.step == "cv":
        cv(a.cohort, k)
    elif not (a.latent and a.cv_run):
        ap.error("final needs --latent and --cv-run")
    else:
        final(a.cohort, k, a.latent, Path(a.cv_run), a.method)
