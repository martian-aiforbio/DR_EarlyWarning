"""
PMW-inspired classifier (after PMW, Yang et al., Nat Commun 2025; re-implemented from the paper's description and
adapted for classification, not an exact reproduction).
One token per feature: value embedding (32) + feature-identity embedding + fluid-source embedding; 1-layer 4-head
self-attention among one patient's tokens (across fluids for joint input); mean pooling -> 256-d shared
representation + residual block -> MLP head (1 logit for binary, one logit per class otherwise).
Training: Adam; class-weighted loss (weights from the current training fold only); early stopping on validation
loss only (patience 10, at most 200 epochs).
"""
import copy

import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BATCH, EPOCHS, SMOKE_EPOCHS, PATIENCE = 16, 200, 5, 10
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class PMWNet(nn.Module):
    def __init__(self, n_feat, n_out, dropout, srcs, d=32, hidden=256):
        super().__init__()
        self.val, self.fid = nn.Linear(1, d), nn.Embedding(n_feat, d)
        self.src = nn.Embedding(int(max(srcs)) + 1, d)
        self.register_buffer("srcs", torch.as_tensor(srcs, dtype=torch.long))
        self.enc = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout, batch_first=True, norm_first=True)
        self.proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU())
        self.res = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, 64), nn.GELU(),
                                  nn.Linear(64, n_out))

    def forward(self, x):
        h = self.val(x.unsqueeze(-1)) + self.fid.weight + self.src(self.srcs)
        z = self.proj(self.enc(h).mean(1))
        return self.head(z + self.res(z))


def source_ids(columns):
    """Fluid-source ids from column prefixes for joint input (plasma__ -> 0, vitreous__ -> 1); all 0 for one fluid."""
    prefix = pd.Index(columns).str.extract(r"^(.+?)__", expand=False).fillna("")
    return pd.factorize(prefix)[0].tolist()


def T(a, dtype=np.float32):
    return torch.as_tensor(np.asarray(a, dtype=dtype))


class PMW:
    def __init__(self, cfg, n_classes, seed=0, epochs=EPOCHS):
        self.cfg, self.n_classes, self.seed, self.epochs = cfg, n_classes, seed, epochs
        self.binary = n_classes == 2

    def _net(self, n_feat, srcs):
        return PMWNet(n_feat, 1 if self.binary else self.n_classes, self.cfg["dropout"], srcs).to(DEV)

    def _logits(self, x):
        out = self.net(x)
        return out.squeeze(-1) if self.binary else out

    def fit(self, Xtr, ytr, Xva, yva):
        torch.manual_seed(self.seed)
        self.net = self._net(Xtr.shape[1], source_ids(Xtr.columns))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg["lr"])
        if self.binary:                                                 # class weights from the training fold only
            lossf = nn.BCEWithLogitsLoss(pos_weight=T((ytr == 0).sum() / (ytr == 1).sum()).to(DEV))
            ty = np.float32
        else:
            w = len(ytr) / (self.n_classes * np.bincount(ytr, minlength=self.n_classes))
            lossf, ty = nn.CrossEntropyLoss(weight=T(w).to(DEV)), np.int64
        dl = DataLoader(TensorDataset(T(Xtr), T(ytr, ty)), BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(self.seed))
        Xv, yv, best, wait, hist = T(Xva).to(DEV), T(yva, ty).to(DEV), np.inf, 0, []
        for ep in range(self.epochs):
            self.net.train(); tl = []
            for xb, yb in dl:
                opt.zero_grad(); loss = lossf(self._logits(xb.to(DEV)), yb.to(DEV)); loss.backward(); opt.step()
                tl.append(loss.item())
            self.net.eval()
            with torch.no_grad():
                vl = lossf(self._logits(Xv), yv).item()
            hist.append((ep, np.mean(tl), vl))
            if vl < best:
                best, wait, state = vl, 0, copy.deepcopy(self.net.state_dict())
            elif (wait := wait + 1) >= PATIENCE:                        # early stopping on validation loss only
                break
        self.net.load_state_dict(state)
        self.history = pd.DataFrame(hist, columns=["epoch", "train_loss", "val_loss"])
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        self.net.eval()
        out = self._logits(T(X).to(DEV))
        if self.binary:
            p = torch.sigmoid(out).cpu().numpy()
            return np.column_stack([1 - p, p])
        return torch.softmax(out, 1).cpu().numpy()

    def save(self, d):
        torch.save({"state": self.net.state_dict(), "cfg": self.cfg, "n_classes": self.n_classes,
                    "n_feat": len(self.net.srcs), "srcs": self.net.srcs.tolist()}, d / "model.pt")
        self.history.to_csv(d / "loss_history.csv", index=False)

    @classmethod
    def load(cls, d):
        ck = torch.load(d / "model.pt", map_location=DEV)
        m = cls(ck["cfg"], ck["n_classes"])
        m.net = m._net(ck["n_feat"], ck["srcs"])
        m.net.load_state_dict(ck["state"])
        return m
