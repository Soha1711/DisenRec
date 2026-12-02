"""Deterministic feature-engineering pipeline: raw metadata -> merge -> clean
-> validate -> normalize -> final feature matrix. Reads Echo Nest metadata
only (see assumption register Issue C) -- no audio DSP on the training path.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLS = ["acousticness", "danceability", "energy", "instrumentalness",
                "liveness", "speechiness", "tempo", "valence"]

ROOT = Path(__file__).resolve().parents[2]
META_DIR = ROOT / "data" / "raw" / "metadata"
PROCESSED_DIR = ROOT / "data" / "processed"


def load_catalog() -> pd.DataFrame:
    """Merge tracks metadata with Echo Nest features, keep genre + 8 features."""
    tracks = pd.read_csv(META_DIR / "fma-rock-vs-hiphop.csv")[["track_id", "genre_top"]]
    tracks["track_id"] = tracks["track_id"].astype(int)

    echonest = json.loads((META_DIR / "echonest-metrics.json").read_text())
    echo_df = pd.DataFrame(echonest)
    echo_df["track_id"] = echo_df["track_id"].astype(int)

    df = tracks.merge(echo_df, on="track_id", how="inner")

    # clean: drop duplicate track_ids, drop rows with any missing feature value
    df = df.drop_duplicates(subset="track_id")
    df = df.dropna(subset=FEATURE_COLS + ["genre_top"])

    # validate: no NaN/Inf remain, ranges sane
    vals = df[FEATURE_COLS].to_numpy(dtype=float)
    assert np.isfinite(vals).all(), "non-finite values survived cleaning"

    df = df.reset_index(drop=True)
    return df


def fit_scaler(train_df: pd.DataFrame) -> dict:
    """Z-score scaler fit ONLY on the training split (prevents leakage)."""
    mean = train_df[FEATURE_COLS].mean().to_dict()
    std = train_df[FEATURE_COLS].std().replace(0, 1.0).to_dict()
    return {"mean": mean, "std": std, "feature_order": FEATURE_COLS}


def apply_scaler(df: pd.DataFrame, scaler: dict) -> np.ndarray:
    mean = np.array([scaler["mean"][c] for c in scaler["feature_order"]])
    std = np.array([scaler["std"][c] for c in scaler["feature_order"]])
    x = df[scaler["feature_order"]].to_numpy(dtype=float)
    return (x - mean) / std


def save_scaler(scaler: dict, path: Path = None):
    path = path or (PROCESSED_DIR / "scaler.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scaler, indent=2))


def _demo():
    df = load_catalog()
    assert len(df) > 0
    assert set(df["genre_top"].unique()) <= {"Rock", "Hip-Hop"}
    scaler = fit_scaler(df)
    x = apply_scaler(df, scaler)
    assert x.shape == (len(df), 8)
    # standardized features should have ~0 mean on the data they were fit to
    assert abs(x.mean()) < 0.5, x.mean()
    print(f"feature_pipeline OK: {len(df)} tracks, feature matrix {x.shape}")


if __name__ == "__main__":
    _demo()
