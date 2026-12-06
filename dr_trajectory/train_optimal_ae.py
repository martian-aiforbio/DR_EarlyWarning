"""Train and evaluate the standalone 16D paired-proteomics autoencoder."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
FLUIDS = ("plasma", "vitreous")
FEATURES = 1196
HIDDEN = 32
LATENT = 16
SEEDS = (42, 43, 44)
EPOCHS = 200
LR = 1e-3
WEIGHT_DECAY = 1e-4


def read_olink(path: Path) -> tuple[pd.DataFrame, list[str]]:
    sheet = pd.read_excel(path, header=None, engine="openpyxl")
    assays = sheet.iloc[3, 1:]
    assay_columns = np.flatnonzero(
        (assays.notna() & ~assays.isin(["Plate ID", "QC Warning"])).to_numpy()
    ) + 1
    sample_ids = sheet.iloc[7:, 0].dropna().astype(str).str.strip()
    if sample_ids.duplicated().any() or len(assay_columns) != FEATURES:
        raise ValueError(f"{path.name}: expected unique sample rows and {FEATURES} assay columns")
    matrix = sheet.iloc[sample_ids.index, assay_columns].apply(pd.to_numeric, errors="coerce")
    matrix.index = sample_ids.to_numpy()
    return matrix, sheet.iloc[3, assay_columns].astype(str).tolist()


def load_frozen_cohort(data_dir: Path, test_file: Path):
    plasma, plasma_assays = read_olink(data_dir / "Plasma_proteomics.xlsx")
    vitreous, vitreous_assays = read_olink(data_dir / "Vitreous_proteomics.xlsx")
    if plasma_assays != vitreous_assays:
        raise ValueError("Assay order differs between fluids")
    clinical = pd.read_csv(data_dir / "clinical_data 疾病分组(1).csv", dtype=str)
    labels = {"Non_DM": "Non-DM", "Non_DR": "Non-DR", "PDR": "PDR"}
    paired = clinical.loc[
        clinical.Group.isin(labels)
        & clinical.SampleID_plasma.isin(plasma.index)
        & clinical.SampleID_vh.isin(vitreous.index)
    ].copy()
    id_columns = ["SubjectID", "SampleID_plasma", "SampleID_vh"]
    if paired[id_columns].isna().any().any() or any(
        paired[c].duplicated().any() for c in id_columns
    ):
        raise ValueError("Expected one unique patient and one sample per fluid in each paired row")
    paired["label"] = paired.Group.map(labels)
    paired = paired.set_index("SubjectID")
    test = pd.read_csv(test_file, dtype=str)
    if list(test.columns) != ["patient_id", "label"] or test.isna().any().any():
        raise ValueError("Frozen test CSV requires nonmissing patient_id and label columns")
    test = test.set_index("patient_id")
    if test.empty or not test.index.is_unique or not test.index.isin(paired.index).all():
        raise ValueError("Frozen test must contain unique patients from the paired cohort")
    if list(paired.loc[test.index, "label"]) != list(test.label):
        raise ValueError("Frozen test labels differ from the paired cohort")
    train_ids = paired.index[~paired.index.isin(test.index)]
    if train_ids.empty:
        raise ValueError("No paired training patients")

    def matrices(ids):
        patients = paired.loc[ids]
        return (
            plasma.loc[patients.SampleID_plasma].to_numpy(dtype=np.float32),
            vitreous.loc[patients.SampleID_vh].to_numpy(dtype=np.float32),
        )

    return matrices(train_ids), matrices(test.index), plasma_assays, train_ids, test.index


def fit_preprocessing(train: np.ndarray) -> dict[str, np.ndarray]:
    observed = np.isfinite(train)
    if not observed.any(axis=0).all():
        raise ValueError("An assay is entirely missing in training. The model requires 1196 assays.")
    median = np.nanmedian(np.where(observed, train, np.nan), axis=0)
    filled = np.where(observed, train, median)
    scale = filled.std(axis=0)
    scale[scale < 1e-6] = 1.0
    return {"median": median, "mean": filled.mean(axis=0), "scale": scale}


def standardize(raw: np.ndarray, stats: dict[str, np.ndarray]) -> torch.Tensor:
    filled = np.where(np.isfinite(raw), raw, stats["median"])
    return torch.from_numpy(((filled - stats["mean"]) / stats["scale"]).astype(np.float32))


class OptimalAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.plasma_encoder = nn.Sequential(nn.Linear(FEATURES, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, LATENT))
        self.vitreous_encoder = nn.Sequential(nn.Linear(FEATURES, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, LATENT))
        self.fusion = nn.Linear(2 * LATENT, LATENT)
        self.plasma_decoder = nn.Sequential(nn.Linear(LATENT, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, FEATURES))
        self.vitreous_decoder = nn.Sequential(nn.Linear(LATENT, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, FEATURES))

    def encode(self, plasma: torch.Tensor, vitreous: torch.Tensor) -> torch.Tensor:
        return self.fusion(torch.cat((self.plasma_encoder(plasma), self.vitreous_encoder(vitreous)), dim=1))

    def forward(self, plasma: torch.Tensor, vitreous: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(plasma, vitreous)
        return self.plasma_decoder(z), self.vitreous_decoder(z)


def train_model(inputs, masks, seed: int, *, npx_scales=None, after_epoch=None) -> OptimalAE:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = OptimalAE().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scales = npx_scales if npx_scales is not None else (1.0, 1.0)
    for epoch in range(1, EPOCHS + 1):
        residuals = ((pred - target) * scale for pred, target, scale in zip(model(*inputs), inputs, scales))
        p_mse, v_mse = (residual[mask].square().mean() for residual, mask in zip(residuals, masks))
        optimizer.zero_grad()
        (0.5 * p_mse + 0.5 * v_mse).backward()
        optimizer.step()
        if after_epoch is not None:
            after_epoch(epoch, model)
    return model.eval()


@torch.inference_mode()
def predict_npx(models, test_inputs, stats):
    predictions = [model(*test_inputs) for model in models]
    return tuple(
        torch.stack(seed_predictions).mean(dim=0).numpy().astype(np.float64) * state["scale"]
        + state["mean"]
        for seed_predictions, state in zip(zip(*predictions), stats)
    )


def patient_mean_mse(prediction: np.ndarray, raw: np.ndarray) -> float:
    observed = np.isfinite(raw)
    counts = observed.sum(axis=1)
    if np.any(counts == 0) or not np.isfinite(prediction).all():
        raise ValueError("MSE requires finite predictions and observed targets in each fluid for each patient")
    squared = np.where(observed, (prediction - raw) ** 2, 0.0)
    return float((squared.sum(axis=1) / counts).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent / "数据")
    parser.add_argument("--test-split", type=Path, default=ROOT / "protein131_frozen" / "test.csv")
    parser.add_argument("--output-dir", type=Path, help="Optional new directory for weights, preprocessing and metrics")
    parser.add_argument("--loss", choices=("standardized", "npx"), default="standardized",
                        help="Scale on which to compute the masked training MSE")
    parser.add_argument("--save-history", action="store_true", help="Save per-epoch NPX MSE for each seed")
    args = parser.parse_args()
    if args.output_dir is not None and args.output_dir.exists():
        parser.error("--output-dir must be a new directory")
    if args.save_history and args.output_dir is None:
        parser.error("--save-history requires --output-dir")
    torch.set_num_threads(2)
    train_raw, test_raw, assays, train_ids, test_ids = load_frozen_cohort(args.data_dir, args.test_split)
    stats = tuple(fit_preprocessing(raw) for raw in train_raw)
    train_inputs = tuple(standardize(raw, state) for raw, state in zip(train_raw, stats))
    masks = tuple(torch.from_numpy(np.isfinite(raw)) for raw in train_raw)
    test_inputs = tuple(standardize(raw, state) for raw, state in zip(test_raw, stats))
    scales = tuple(torch.from_numpy(state["scale"]) for state in stats) if args.loss == "npx" else None
    history = []

    def record_epoch(epoch, model):
        scores = []
        for inputs, raw in ((train_inputs, train_raw), (test_inputs, test_raw)):
            pred = predict_npx([model], inputs, stats)
            scores.append(sum(patient_mean_mse(x, y) for x, y in zip(pred, raw)) / 2)
        history.append((seed, epoch, *scores))

    models = []
    for seed in SEEDS:
        models.append(train_model(train_inputs, masks, seed, npx_scales=scales,
                                  after_epoch=record_epoch if args.save_history else None))
    predictions = predict_npx(models, test_inputs, stats)
    p_mse, v_mse = (patient_mean_mse(pred, raw) for pred, raw in zip(predictions, test_raw))
    report = {
        "n_train": len(train_ids),
        "n_test": len(test_ids),
        "config": {"latent_dim": LATENT, "hidden_dim": HIDDEN, "seeds": SEEDS, "epochs": EPOCHS,
                   "optimizer": "Adam", "learning_rate": LR, "weight_decay": WEIGHT_DECAY,
                   "loss_scale": args.loss},
        "npx_mse": {"plasma": p_mse, "vitreous": v_mse, "paired": 0.5 * (p_mse + v_mse)},
        "holdout_note": "历史留出集被复用，本轮结果为非独立确认",
    }
    result = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for seed, model in zip(SEEDS, models):
            torch.save(model.state_dict(), args.output_dir / f"ae_seed{seed}.pt")
        np.savez_compressed(
            args.output_dir / "preprocessing.npz", assay_order=np.asarray(assays, dtype=str),
            **{f"{fluid}_{key}": value for fluid, state in zip(FLUIDS, stats) for key, value in state.items()},
        )
        (args.output_dir / "metrics.json").write_text(result + "\n", encoding="utf-8")
        if args.save_history:
            with (args.output_dir / "epoch_npx_mse.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("seed", "epoch", "train_paired_npx_mse", "holdout_paired_npx_mse"))
                writer.writerows(history)
    print(result)


if __name__ == "__main__":
    main()
