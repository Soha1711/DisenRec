"""Real training loop for DisenRec (and the no-GRL ablation). Deterministic
seed, early stopping on validation total loss, checkpointing, per-epoch
metrics logged to JSON (not printed and discarded)."""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from disenrec.dataset.feature_pipeline import load_catalog, fit_scaler, apply_scaler, save_scaler, FEATURE_COLS
from disenrec.dataset.splitter import stratified_split
from disenrec.dataset.triplet_generator import make_triplets
from disenrec.models.disenrec import DisenRec
from disenrec.losses.total_loss import total_loss

ROOT = Path(__file__).resolve().parents[2]
GENRES = ["Hip-Hop", "Rock"]  # fixed label order for reproducibility
GENRE_TO_IDX = {g: i for i, g in enumerate(GENRES)}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TripletFeatureDataset(Dataset):
    def __init__(self, triplets: pd.DataFrame, features: dict, genres: dict):
        self.triplets = triplets.reset_index(drop=True)
        self.features = features  # track_id -> np.array(8,)
        self.genres = genres      # track_id -> int label

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, i):
        row = self.triplets.iloc[i]
        a, p, n = row.anchor, row.positive, row.negative
        return (
            torch.tensor(self.features[a], dtype=torch.float32),
            torch.tensor(self.features[p], dtype=torch.float32),
            torch.tensor(self.features[n], dtype=torch.float32),
            self.genres[a],
        )


def build_feature_and_genre_maps(df: pd.DataFrame, scaler: dict):
    x = apply_scaler(df, scaler)
    features = {tid: x[i] for i, tid in enumerate(df.track_id)}
    genres = {tid: GENRE_TO_IDX[g] for tid, g in zip(df.track_id, df.genre_top)}
    return features, genres


def run_training(use_grl: bool = True, max_epochs: int = 60, patience: int = 8,
                  lr: float = 1e-3, batch_size: int = 64, grl_lambda: float = 1.0,
                  seed: int = 42, out_dir: Path = None, quiet: bool = False,
                  lambda_adv: float = 1.0, lambda_bpr: float = 1.0, lambda_recon: float = 1.0):
    """lambda_adv/lambda_bpr/lambda_recon default to the documented full
    loss (all 1.0). Phase 16 ablation experiments (exp_no_bpr, exp_no_recon)
    call this with one of them set to 0.0."""
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_catalog()
    train_df, val_df, test_df = stratified_split(df, seed=seed)
    scaler = fit_scaler(train_df)
    save_scaler(scaler, out_dir / "scaler.json")

    train_feat, train_genre = build_feature_and_genre_maps(train_df, scaler)
    val_feat, val_genre = build_feature_and_genre_maps(val_df, scaler)

    train_triplets = make_triplets(train_df, n_per_anchor=1, seed=seed)
    val_triplets = make_triplets(val_df, n_per_anchor=1, seed=seed)

    train_ds = TripletFeatureDataset(train_triplets, train_feat, train_genre)
    val_ds = TripletFeatureDataset(val_triplets, val_feat, val_genre)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = DisenRec(input_dim=len(FEATURE_COLS), num_genres=len(GENRES),
                      grl_lambda=grl_lambda, use_grl=use_grl)
    optim = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    best_val = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_parts_sum = {"recon": 0.0, "adv": 0.0, "bpr": 0.0, "total": 0.0}
        n_batches = 0
        for a, p, n, genre_label in train_loader:
            out_a = model(a)
            with torch.no_grad():
                pass
            out_p = model(p)
            out_n = model(n)
            loss, parts = total_loss(
                out_a["recon"], a, out_a["genre_logits"], genre_label,
                out_a["z_mood"], out_p["z_mood"], out_n["z_mood"],
                lambda_adv=lambda_adv, lambda_bpr=lambda_bpr, lambda_recon=lambda_recon,
            )
            optim.zero_grad()
            loss.backward()
            optim.step()
            for k in train_parts_sum:
                train_parts_sum[k] += parts[k]
            n_batches += 1
        train_avg = {k: v / max(n_batches, 1) for k, v in train_parts_sum.items()}

        model.eval()
        val_parts_sum = {"recon": 0.0, "adv": 0.0, "bpr": 0.0, "total": 0.0}
        n_val_batches = 0
        with torch.no_grad():
            for a, p, n, genre_label in val_loader:
                out_a = model(a)
                out_p = model(p)
                out_n = model(n)
                _, parts = total_loss(
                    out_a["recon"], a, out_a["genre_logits"], genre_label,
                    out_a["z_mood"], out_p["z_mood"], out_n["z_mood"],
                    lambda_adv=lambda_adv, lambda_bpr=lambda_bpr, lambda_recon=lambda_recon,
                )
                for k in val_parts_sum:
                    val_parts_sum[k] += parts[k]
                n_val_batches += 1
        val_avg = {k: v / max(n_val_batches, 1) for k, v in val_parts_sum.items()}

        history.append({"epoch": epoch, "train": train_avg, "val": val_avg})
        if not quiet:
            print(f"epoch {epoch:3d} | train_total {train_avg['total']:.4f} | "
                  f"val_total {val_avg['total']:.4f} (recon {val_avg['recon']:.4f} "
                  f"adv {val_avg['adv']:.4f} bpr {val_avg['bpr']:.4f})")

        if val_avg["total"] < best_val - 1e-5:
            best_val = val_avg["total"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(model.state_dict(), out_dir / "best_model.pt")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                if not quiet:
                    print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, best val {best_val:.4f})")
                break

    torch.save(model.state_dict(), out_dir / "latest_model.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "config.json").write_text(json.dumps({
        "use_grl": use_grl, "max_epochs": max_epochs, "patience": patience,
        "lr": lr, "batch_size": batch_size, "grl_lambda": grl_lambda, "seed": seed,
        "lambda_adv": lambda_adv, "lambda_bpr": lambda_bpr, "lambda_recon": lambda_recon,
        "best_epoch": best_epoch, "best_val_total": best_val,
        "n_train_tracks": len(train_df), "n_val_tracks": len(val_df), "n_test_tracks": len(test_df),
    }, indent=2))

    return {
        "model": model, "history": history, "best_val": best_val, "best_epoch": best_epoch,
        "train_df": train_df, "val_df": val_df, "test_df": test_df, "scaler": scaler,
    }


if __name__ == "__main__":
    result = run_training(use_grl=True, max_epochs=60, patience=8, out_dir=ROOT / "checkpoints" / "best_model")
    print("Training finished. Best epoch:", result["best_epoch"], "Best val loss:", result["best_val"])
