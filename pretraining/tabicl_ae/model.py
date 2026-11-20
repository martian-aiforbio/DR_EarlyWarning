"""
Autoencoder head on a fixed input representation h; reconstructs the standardised plasma and vitreous features.
  TabICL-AE: h = frozen TabICL row embeddings (plasma 512 + vitreous 512) -> linear projection -> z
  real-only AE (baseline): h = the standardised features themselves -> one hidden layer -> z
  decoder (both): z -> 64 -> plasma + vitreous features, one decoder shared by the two fluids
Training: full-batch AdamW; loss = MSE averaged within each fluid, then summed; Gaussian noise on z (smoother latent
for flow matching); fluid dropout: one fluid's input zeroed with probability P_DROP, both fluids still reconstructed.
"""
import torch
from torch import nn

HIDDEN, DROPOUT, NOISE, P_DROP, LR, WD, MAX_EPOCHS, PATIENCE = 64, 0.2, 0.1, 0.3, 1e-3, 1e-3, 3000, 200


class AE(nn.Module):
    def __init__(self, in_dims, out_dims, latent, deep):
        super().__init__()
        self.cfg = dict(in_dims=list(in_dims), out_dims=list(out_dims), latent=latent, deep=deep)
        self.enc = nn.Sequential(nn.Linear(sum(in_dims), HIDDEN), nn.GELU(), nn.Dropout(DROPOUT),
                                 nn.Linear(HIDDEN, latent)) if deep else nn.Linear(sum(in_dims), latent)
        self.dec = nn.Sequential(nn.Linear(latent, HIDDEN), nn.GELU(), nn.Dropout(DROPOUT),
                                 nn.Linear(HIDDEN, sum(out_dims)))

    def forward(self, h, noise=0.0):
        z = self.enc(h)
        return self.dec(z + noise * torch.randn_like(z))


def t(a):
    return torch.as_tensor(a, dtype=torch.float32)


def only(h, in_dims, fluid):  # keep one fluid's input ("plasma" / "vitreous"), zero the other
    h = t(h).clone()
    if fluid == "plasma":
        h[:, in_dims[0]:] = 0
    else:
        h[:, :in_dims[0]] = 0
    return h


def loss_fn(xh, x, out_dims):
    p = out_dims[0]
    return ((xh[:, :p] - x[:, :p]) ** 2).mean() + ((xh[:, p:] - x[:, p:]) ** 2).mean()


def fit(h, x, in_dims, out_dims, latent, deep, val=None, epochs=MAX_EPOCHS, seed=0):
    """Returns (model, best epoch). With val=(h_val, x_val): early stopping on the validation loss."""
    torch.manual_seed(seed)
    m, h, x = AE(in_dims, out_dims, latent, deep), t(h), t(x)
    opt = torch.optim.AdamW(m.parameters(), LR, weight_decay=WD)
    best, best_ep, state = float("inf"), epochs, None
    for ep in range(1, epochs + 1):
        m.train()
        hin, r = h.clone(), torch.rand(len(h))
        hin[r < P_DROP / 2, :in_dims[0]] = 0                         # drop plasma
        hin[(r >= P_DROP / 2) & (r < P_DROP), in_dims[0]:] = 0       # drop vitreous
        loss = loss_fn(m(hin, NOISE), x, out_dims)
        opt.zero_grad(); loss.backward(); opt.step()
        if val is not None:
            m.eval()
            with torch.no_grad():
                v = loss_fn(m(t(val[0])), t(val[1]), out_dims).item()
            if v < best:
                best, best_ep, state = v, ep, {k: w.clone() for k, w in m.state_dict().items()}
            elif ep - best_ep >= PATIENCE:
                break
    if state is not None:
        m.load_state_dict(state)
    return m.eval(), best_ep


@torch.no_grad()
def encode(m, h):
    return m.eval().enc(t(h)).numpy()


@torch.no_grad()
def decode(m, z):
    return m.eval().dec(t(z)).numpy()


def decode_profiles(decoder_file, z):
    """For flow matching: z as in z_table.csv (standardised) -> {"plasma": DataFrame, "vitreous": DataFrame} on the
    original scale of the features (metabolomics: log1p intensity; proteomics: NPX). Works for both the TabICL-AE and
    the PCA decoder.pt. Needs only torch + pandas."""
    import pandas as pd
    ck = torch.load(decoder_file, weights_only=False)
    zr = t(z) * ck["z_sd"].float() + ck["z_mean"].float()
    if ck.get("method") == "pca":                                   # files from the first version have no "method"
        xs = (zr @ ck["components"].float() + ck["pca_mean"].float()).numpy()
    else:
        m = AE(**ck["cfg"])
        m.load_state_dict(ck["state_dict"])
        xs = decode(m, zr)
    out, i = {}, 0
    for f, d in zip(ck["fluids"], ck.get("out_dims") or ck["cfg"]["out_dims"]):
        out[f] = pd.DataFrame(xs[:, i:i + d] * ck["scale"][f] + ck["mean"][f], columns=ck["features"][f])
        i += d
    return out
