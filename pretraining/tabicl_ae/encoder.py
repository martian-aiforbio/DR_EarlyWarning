"""
Frozen TabICL encoder (TabICLv2, Qu et al. 2026): pretrained on synthetic SCM priors only, never trained here.
Row embedding = TabICL column-wise embedding -> row-wise interaction (4 CLS x 128 = 512 dims); the ICL / label head
is not used. Context = the rows passed as `ctx` (the training part of a fold, or the whole development set for the
final model): column embeddings attend to the context only, so a query row never changes another row's embedding.
Label-free: the target-aware column embedding gets a constant dummy target. No ensembling or feature shuffling,
so the embeddings are deterministic. Input scaling = TabICL's own preprocessing ("none" + outlier clipping), fitted on ctx.
"""
import numpy as np, torch
from huggingface_hub import hf_hub_download
from tabicl._model import TabICL
from tabicl._sklearn.preprocessing import PreprocessingPipeline

REPO_ID, CKPT = "jingang/TabICL", "tabicl-classifier-v2-20260212.ckpt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_tabicl():
    ck = torch.load(hf_hub_download(REPO_ID, CKPT), map_location="cpu", weights_only=True)
    m = TabICL(**ck["config"])
    m.load_state_dict(ck["state_dict"])
    return m.to(DEVICE).eval()


@torch.no_grad()
def embed(model, ctx, query):
    """ctx (n_ctx, d), query (n_q, d) -> row embeddings (n_ctx + n_q, 512), context rows first."""
    pp = PreprocessingPipeline("none").fit(np.asarray(ctx, np.float32))
    X = np.vstack([pp.transform(np.asarray(ctx, np.float32)), pp.transform(np.asarray(query, np.float32))])
    X = torch.tensor(X, dtype=torch.float32, device=DEVICE)[None]
    y = torch.zeros(1, len(ctx), device=DEVICE)                     # constant dummy target -> no label information
    return model.row_interactor(model.col_embedder(X, y_train=y))[0].float().cpu().numpy()
