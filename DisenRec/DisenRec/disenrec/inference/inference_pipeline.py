"""Phase 14 orchestration: catalog -> model -> Recommender -> explanation,
for a track_id already in the catalog (see Issue I for why this takes a
catalog track_id rather than a raw MP3 upload)."""
import json
from pathlib import Path

import torch

from disenrec.dataset.feature_pipeline import load_catalog, apply_scaler, FEATURE_COLS
from disenrec.models.disenrec import DisenRec
from disenrec.inference.recommender import Recommender
from disenrec.inference.explanation import explain_recommendation

ROOT = Path(__file__).resolve().parents[2]


def load_pipeline(exp_dir: Path):
    exp_dir = Path(exp_dir)
    config = json.loads((exp_dir / "config.json").read_text())
    scaler = json.loads((exp_dir / "scaler.json").read_text())
    df = load_catalog()
    x_scaled = apply_scaler(df, scaler)
    model = DisenRec(input_dim=len(FEATURE_COLS), num_genres=2,
                      use_grl=config["use_grl"], grl_lambda=config.get("grl_lambda", 1.0))
    model.load_state_dict(torch.load(exp_dir / "best_model.pt", weights_only=True))
    recommender = Recommender(model, df.track_id.tolist(), x_scaled)
    return df, recommender


def recommend_for_track(df, recommender: Recommender, track_id: int, top_n: int = 10) -> list:
    idx = recommender.track_ids.index(track_id)
    order, sims = recommender.recommend(idx, top_n=top_n)
    query_raw = df.iloc[idx][FEATURE_COLS].to_numpy(dtype=float)
    results = []
    for j, sim in zip(order, sims):
        rec_row = df.iloc[j]
        rec_raw = rec_row[FEATURE_COLS].to_numpy(dtype=float)
        explanation = explain_recommendation(query_raw, rec_raw, FEATURE_COLS, latent_similarity=sim)
        results.append({
            "track_id": int(rec_row.track_id), "genre": rec_row.genre_top,
            "z_mood_cosine_similarity": float(sim), "explanation": explanation,
        })
    return results


def _demo():
    df, rec = load_pipeline(ROOT / "experiments" / "exp_full")
    sample_id = int(df.track_id.iloc[0])
    results = recommend_for_track(df, rec, sample_id, top_n=5)
    assert len(results) == 5
    print(f"inference_pipeline OK: recommendations for track {sample_id}:")
    for r in results:
        print(" ", r["track_id"], r["genre"], round(r["z_mood_cosine_similarity"], 3))


if __name__ == "__main__":
    _demo()
