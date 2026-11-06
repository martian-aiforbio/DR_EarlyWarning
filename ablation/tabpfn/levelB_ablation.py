"""
levelB_ablation.py -- Level B: pretraining / architecture ablation on nanoTabPFN
(B3, changing the prior, will be added later)

Usage: put this file, nanoTabPFN's model.py and train.py, and the prior dump 300k_150x5_2.h5 in one folder, then:
  python levelB_ablation.py --quick     # smoke test: a few minutes, only checks that the pipeline runs; results are not meaningful
  python levelB_ablation.py             # full run: 8 variants x 3 seeds, results written to levelB_out/
Trained models are saved; after an interruption, re-running skips the ones already trained.
"""
import argparse
import time
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import schedulefree
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn import datasets as skd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import NanoTabPFNModel, TransformerEncoderLayer   # original nanoTabPFN code
from train import PriorDumpDataLoader, get_default_device

E, HEADS, MLP, LAYERS = 96, 4, 192, 3     # same as the default config in the nanoTabPFN README
MAX_FEATURES = 5                          # prior datasets have at most 5 features, so evaluation also uses 5

# ---------------- Step 1: variants to compare ----------------
# arch: cell = one token per cell (original nanoTabPFN); row = one token per sample (as in mini_tabpfn)
# feature / sample: attn = normal attention; uniform = attention with weights forced to be equal (cannot select what to attend to); none = removed
# frac: pretraining steps as a fraction of the full 2500 steps
VARIANTS = {
    "full":                     dict(arch="cell", feature="attn",    sample="attn",    frac=1.0),
    "B1_no_pretrain":           dict(arch="cell", feature="attn",    sample="attn",    frac=0.0),
    "B2_steps10pct":            dict(arch="cell", feature="attn",    sample="attn",    frac=0.1),
    "B2_steps50pct":            dict(arch="cell", feature="attn",    sample="attn",    frac=0.5),
    "B4_no_feature_attn":       dict(arch="cell", feature="none",    sample="attn",    frac=1.0),
    "B4_uniform_feature_attn":  dict(arch="cell", feature="uniform", sample="attn",    frac=1.0),
    "B4_per_row":               dict(arch="row",  feature="-",       sample="attn",    frac=1.0),
    "B5_uniform_sample_attn":   dict(arch="cell", feature="attn",    sample="uniform", frac=1.0),
}


# ---------------- Step 2: Transformer layer with switchable components ----------------
class AblatedLayer(TransformerEncoderLayer):
    """Same structure as nanoTabPFN's TransformerEncoderLayer, except that attention in either direction can be replaced or removed."""

    def __init__(self, feature="attn", sample="attn"):
        super().__init__(E, HEADS, MLP)
        self.feature, self.sample = feature, sample
        self.feature_pool = nn.Linear(E, E)   # for uniform mode: mean, then a linear layer (= attention with all-equal weights)
        self.sample_pool = nn.Linear(E, E)

    def forward(self, src, train_test_split_index):
        B, R, C, _ = src.shape
        n = train_test_split_index
        # across features: cells (features + label) of the same sample exchange information
        x = src.reshape(B * R, C, E)
        if self.feature == "attn":
            x = self.self_attention_between_features(x, x, x, need_weights=False)[0] + x
        elif self.feature == "uniform":
            x = self.feature_pool(x.mean(dim=1, keepdim=True)).expand_as(x) + x
        src = self.norm1(x.reshape(B, R, C, E))          # feature == "none" skips this step
        # across samples: samples in the same column exchange information; every sample attends only to train samples
        x = src.transpose(1, 2).reshape(B * C, R, E)
        if self.sample == "attn":
            train = x[:, :n]
            left = self.self_attention_between_datapoints(train, train, train, need_weights=False)[0]
            right = self.self_attention_between_datapoints(x[:, n:], train, train, need_weights=False)[0]
            x = torch.cat([left, right], dim=1) + x
        elif self.sample == "uniform":
            x = self.sample_pool(x[:, :n].mean(dim=1, keepdim=True)).expand_as(x) + x
        src = self.norm2(x.reshape(B, C, R, E).transpose(2, 1))
        src = self.linear2(F.gelu(self.linear1(src))) + src
        return self.norm3(src)


class RowModel(nn.Module):
    """B4 control: one token per sample (row), attention across samples only; labels are added to train rows as an embedding."""

    def __init__(self):
        super().__init__()
        self.x_enc = nn.Linear(MAX_FEATURES, E)
        self.y_enc = nn.Embedding(2, E)
        self.attn = nn.ModuleList(nn.MultiheadAttention(E, HEADS, batch_first=True) for _ in range(LAYERS))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(E, MLP), nn.GELU(), nn.Linear(MLP, E)) for _ in range(LAYERS))
        self.norm1 = nn.ModuleList(nn.LayerNorm(E) for _ in range(LAYERS))
        self.norm2 = nn.ModuleList(nn.LayerNorm(E) for _ in range(LAYERS))
        self.decoder = nn.Sequential(nn.Linear(E, MLP), nn.GELU(), nn.Linear(MLP, 2))

    def forward(self, src, train_test_split_index):
        x, y = src
        n = train_test_split_index
        mu, sd = x[:, :n].mean(1, keepdim=True), x[:, :n].std(1, keepdim=True) + 1e-20
        x = F.pad(((x - mu) / sd).clip(-100, 100), (0, MAX_FEATURES - x.shape[-1]))
        h = self.x_enc(x)
        h = torch.cat([h[:, :n] + self.y_enc(y[:, :n].long()), h[:, n:]], dim=1)
        for attn, mlp, n1, n2 in zip(self.attn, self.mlp, self.norm1, self.norm2):
            left = attn(h[:, :n], h[:, :n], h[:, :n], need_weights=False)[0]
            right = attn(h[:, n:], h[:, :n], h[:, :n], need_weights=False)[0]
            h = n1(torch.cat([left, right], dim=1) + h)
            h = n2(mlp(h) + h)
        return self.decoder(h[:, n:])


def build(v):
    if v["arch"] == "row":
        return RowModel()
    model = NanoTabPFNModel(E, HEADS, MLP, LAYERS, num_outputs=2)
    model.transformer_blocks = nn.ModuleList(AblatedLayer(v["feature"], v["sample"]) for _ in range(LAYERS))
    return model


# ---------------- Step 3: pretraining (same as nanoTabPFN's train(), plus optimizer.eval() at the end) ----------------
def pretrain(model, prior_path, steps, seed, device, full_steps, batch_size=32, lr=4e-3):
    model.to(device)
    opt = schedulefree.AdamWScheduleFree(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    opt.train()
    if steps > 0:
        with h5py.File(prior_path, "r") as f:
            n_datasets = f["X"].shape[0]
        prior = PriorDumpDataLoader(prior_path, num_steps=steps, batch_size=batch_size, device=device)
        prior.pointer = (seed * full_steps * batch_size) % n_datasets   # each seed uses a different slice of the prior file
        skipped = 0
        for step, d in enumerate(prior):
            n = d["train_test_split_index"]
            # safety check 1: a few prior datasets are broken (NaN, or too few train rows to compute std); skip the batch
            if n < 2 or not (torch.isfinite(d["x"]).all() and torch.isfinite(d["y"]).all()):
                skipped += 1
                continue
            logits = model((d["x"], d["y"][:, :n]), train_test_split_index=n)
            loss = F.cross_entropy(logits.reshape(-1, 2), d["y"][:, n:].reshape(-1).long())   # loss on test rows only
            # safety check 2: skip the update if the loss is not finite, so NaN does not reach the weights
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad()
                continue
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # safety check 3: skip the update if the gradient has NaN / inf
            if not torch.isfinite(grad_norm):
                skipped += 1
                opt.zero_grad()
                continue
            opt.step()
            opt.zero_grad()
            if (step + 1) % 250 == 0:
                print(f"    step {step + 1:5d}  loss {loss.item():.4f}")
        print(f"    skipped {skipped} bad batches")
    opt.eval()      # schedule-free optimizer: switch to the averaged weights, used for both evaluation and saving
    model.eval()
    return model


# ---------------- Step 4: small real datasets for evaluation (all made binary) ----------------
def eval_datasets(quick):
    d = {
        "breast_cancer": skd.load_breast_cancer(return_X_y=True),
        "wine_class0_vs_rest": (lambda X, y: (X, (y == 0).astype(int)))(*skd.load_wine(return_X_y=True)),
        "iris_versicolor_vs_rest": (lambda X, y: (X, (y == 1).astype(int)))(*skd.load_iris(return_X_y=True)),
        "diabetes_high_vs_low": (lambda X, y: (X, (y > np.median(y)).astype(int)))(*skd.load_diabetes(return_X_y=True)),
    }
    return dict(list(d.items())[:2]) if quick else d


@torch.no_grad()
def predict(model, Xtr, ytr, Xte, device):
    x = torch.tensor(np.concatenate([Xtr, Xte]), dtype=torch.float32, device=device)[None]   # [None] = batch dimension
    y = torch.tensor(ytr, dtype=torch.float32, device=device)[None]
    logits = model((x, y), train_test_split_index=len(Xtr))[0]
    return logits.softmax(-1)[:, 1].cpu().numpy()       # probability of class 1


def baselines(n_train):
    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "RF": RandomForestClassifier(n_estimators=200, random_state=0),
        "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=min(5, n_train))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", default="300k_150x5_2.h5")
    ap.add_argument("--quick", action="store_true", help="smoke test: few steps, 1 seed, few repeats")
    a = ap.parse_args()
    device = get_default_device()
    full_steps, seeds, repeats, n_trains = (100, [0], 3, [10, 50]) if a.quick else (2500, [0, 1, 2], 20, [10, 20, 50, 100])
    out = Path("levelB_quick" if a.quick else "levelB_out")
    (out / "models").mkdir(parents=True, exist_ok=True)
    print(f"device = {device}, full_steps = {full_steps}, seeds = {seeds}, output -> {out}")

    # ---- train (or load already trained) all variants ----
    nets = {}
    for name, v in VARIANTS.items():
        for s in seeds:
            path = out / "models" / f"{name}_s{s}.pt"
            torch.manual_seed(s)
            model = build(v)
            state = torch.load(path, map_location=device) if path.exists() else None
            if state is not None and all(torch.isfinite(t).all() for t in state.values()):
                model.load_state_dict(state)
                model.to(device).eval()
            else:
                if state is not None:
                    print(f"[retrain] {name} seed {s}: saved weights contain NaN")
                t0 = time.time()
                print(f"[train] {name} seed {s} ({int(v['frac'] * full_steps)} steps)")
                pretrain(model, a.prior, int(v["frac"] * full_steps), s, device, full_steps)
                if not all(torch.isfinite(p).all() for p in model.state_dict().values()):
                    raise RuntimeError(f"{name} seed {s}: weights still contain NaN after training")
                torch.save(model.state_dict(), path)
                print(f"    done in {time.time() - t0:.0f}s")
            nets[(name, s)] = model

    # ---- evaluate on small real datasets: all models use exactly the same splits and features ----
    rows = []
    for ds, (X, y) in eval_datasets(a.quick).items():
        for n_train in n_trains:
            for r in range(repeats):
                rng = np.random.default_rng(1000 * r + n_train)
                cols = rng.choice(X.shape[1], min(MAX_FEATURES, X.shape[1]), replace=False)   # 5 random features
                Xtr, Xte, ytr, yte = train_test_split(X[:, cols], y, train_size=n_train, stratify=y, random_state=r)
                Xte, yte = Xte[:500], yte[:500]
                task = dict(dataset=ds, n_train=n_train, repeat=r)
                for (name, s), model in nets.items():
                    rows.append(task | dict(model=name, seed=s, auc=roc_auc_score(yte, predict(model, Xtr, ytr, Xte, device))))
                for name, clf in baselines(n_train).items():
                    rows.append(task | dict(model=name, seed=-1, auc=roc_auc_score(yte, clf.fit(Xtr, ytr).predict_proba(Xte)[:, 1])))
        print(f"[eval] {ds} done")
    res = pd.DataFrame(rows)
    res.to_csv(out / "levelB_results.csv", index=False)

    # ---- summary: average over dataset x repeat within each seed, then mean ± SD across seeds ----
    per_seed = res.groupby(["model", "seed", "n_train"]).auc.mean().reset_index()
    summary = per_seed.groupby(["model", "n_train"]).auc.agg(["mean", "std"]).reset_index()
    summary.to_csv(out / "levelB_summary.csv", index=False)
    table = summary.pivot(index="model", columns="n_train", values="mean").round(3)
    print("\nMean test AUC (rows = model, columns = n_train):\n", table)

    # ---- ΔAUC of each variant vs full, and the small-sample-specific effect ----
    full = summary[summary.model == "full"].set_index("n_train")["mean"]
    delta = table.sub(full, axis=1).round(3)
    small, large = [n for n in n_trains if n <= 20] or n_trains[:1], [max(n_trains)]
    delta["Δ_small_n"] = delta[small].mean(axis=1).round(3)
    delta["Δ_large_n"] = delta[large].mean(axis=1).round(3)
    delta["small_minus_large"] = (delta["Δ_small_n"] - delta["Δ_large_n"]).round(3)
    delta.to_csv(out / "levelB_delta_vs_full.csv")
    print("\nΔAUC vs full (negative = worse than full):\n", delta)

    # ---- learning curve figure ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, g in summary.groupby("model"):
        style = "--" if name in ("LR", "RF", "kNN") else "-"
        ax.errorbar(g.n_train, g["mean"], yerr=g["std"].fillna(0), marker="o", ls=style, capsize=3, label=name)
    ax.set_xscale("log")
    ax.set_xticks(n_trains)
    ax.set_xticklabels(n_trains)
    ax.set_xlabel("n_train")
    ax.set_ylabel("mean test AUC")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "levelB_learning_curves.png", dpi=150)
    print(f"\nResults saved to {out.resolve()}")


if __name__ == "__main__":
    main()
