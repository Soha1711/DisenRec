"""Phases 15 (evaluation), 17 (baselines), 18 (cold-start).

Cold-start definition used here (documented, not silently assumed): the
held-out TEST split (10% of the catalog, stratified by genre, seed=42) was
never used in any training triplet for any model below. Evaluating on it
IS the cold-start evaluation -- a separate "cold-start set" would just be
the same test split under a different name, so this script reports one set
of test-split numbers and labels them for both Phase 15 and Phase 18.

Relevance definition: acoustic-feature k-NN proxy (see evaluation/metrics.py
docstring) computed over the RAW (unscaled but z-scored) 8-feature test
matrix, identical across all methods being compared so nobody's home-field
advantage inflates their own numbers.

Baselines (Phase 17):
  - raw_feature_cosine: cosine similarity directly on the same standardized
    8 features used as model input, no learned model at all.
  - genre_only: recommends only within the query's own genre (unit-random
    order within genre). This is a deliberately bad, maximally genre-biased
    baseline included to show genre_bias_ratio's ceiling behavior, not
    because it is expected to win.
"""
import json
from pathlib import Path

import numpy as np
import torch

from disenrec.dataset.feature_pipeline import load_catalog, apply_scaler, FEATURE_COLS
from disenrec.dataset.splitter import stratified_split
from disenrec.models.disenrec import DisenRec
from disenrec.evaluation.metrics import (relevance_sets, precision_recall_ndcg_at_k, genre_coverage,
                                          genre_bias_ratio, intra_list_diversity)

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments"
OUT_DIR = ROOT / "outputs" / "reports"

MODEL_EXPERIMENTS = ["exp_full", "exp_no_grl", "exp_no_bpr", "exp_no_recon", "exp_no_adv", "exp_full_v2"]


def evaluate_embedding(z: np.ndarray, genres: list, relevant: dict, k: int = 10) -> dict:
    z_norm = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
    all_genres = set(genres)
    precisions, recalls, ndcgs, coverages, biases, ilds = [], [], [], [], [], []
    for i in range(len(z)):
        sims = z_norm @ z_norm[i]
        order = np.argsort(-sims)
        order = [j for j in order if j != i][:k]
        p, r, n = precision_recall_ndcg_at_k(order, relevant[i], k=k)
        rec_genres = [genres[j] for j in order]
        precisions.append(p); recalls.append(r); ndcgs.append(n)
        coverages.append(genre_coverage(rec_genres, all_genres))
        biases.append(genre_bias_ratio(rec_genres, genres[i]))
        ilds.append(intra_list_diversity(rec_genres))
    return {
        "precision_at_10": float(np.mean(precisions)),
        "recall_at_10": float(np.mean(recalls)),
        "ndcg_at_10": float(np.mean(ndcgs)),
        "genre_coverage": float(np.mean(coverages)),
        "genre_bias_ratio": float(np.mean(biases)),
        "ild": float(np.mean(ilds)),
        "n_queries": len(z),
    }


def main():
    df = load_catalog()
    train_df, val_df, test_df = stratified_split(df, seed=42)
    genres = list(test_df.genre_top)
    x_raw = test_df[FEATURE_COLS].to_numpy(dtype=float)
    x_raw_z = (x_raw - x_raw.mean(axis=0)) / (x_raw.std(axis=0) + 1e-8)
    relevant = relevance_sets(x_raw_z, k=10)

    results = {
        "OBSERVED_note": "All numbers below are computed on the held-out TEST split "
                         f"(n={len(test_df)}), never used in any training triplet -- "
                         "this doubles as the Phase 18 cold-start evaluation.",
        "models": {},
        "baselines": {},
    }

    for name in MODEL_EXPERIMENTS:
        exp_dir = EXP_DIR / name
        if not (exp_dir / "config.json").exists():
            continue
        config = json.loads((exp_dir / "config.json").read_text())
        scaler = json.loads((exp_dir / "scaler.json").read_text())
        use_grl = config["use_grl"]
        model = DisenRec(input_dim=len(FEATURE_COLS), num_genres=2, use_grl=use_grl,
                          grl_lambda=config.get("grl_lambda", 1.0))
        model.load_state_dict(torch.load(exp_dir / "best_model.pt", weights_only=True))
        model.eval()
        x = apply_scaler(test_df, scaler)
        with torch.no_grad():
            z = model(torch.tensor(x, dtype=torch.float32))["z_mood"].numpy()
        results["models"][name] = evaluate_embedding(z, genres, relevant, k=10)

    # Baseline 1: raw acoustic features, no model
    results["baselines"]["raw_feature_cosine"] = evaluate_embedding(x_raw_z, genres, relevant, k=10)

    # Baseline 2: genre-only (recommend same-genre tracks in fixed dataset order)
    rng = np.random.default_rng(42)
    genre_arr = np.array(genres)
    precisions, recalls, ndcgs, coverages, biases, ilds = [], [], [], [], [], []
    all_genres_set = set(genres)
    for i in range(len(test_df)):
        same_genre_idx = [j for j in range(len(test_df)) if j != i and genre_arr[j] == genre_arr[i]]
        rng.shuffle(same_genre_idx)
        order = same_genre_idx[:10]
        p, r, n = precision_recall_ndcg_at_k(order, relevant[i], k=10)
        rec_genres = [genres[j] for j in order]
        precisions.append(p); recalls.append(r); ndcgs.append(n)
        coverages.append(genre_coverage(rec_genres, all_genres_set))
        biases.append(genre_bias_ratio(rec_genres, genres[i]))
        ilds.append(intra_list_diversity(rec_genres))
    results["baselines"]["genre_only"] = {
        "precision_at_10": float(np.mean(precisions)), "recall_at_10": float(np.mean(recalls)),
        "ndcg_at_10": float(np.mean(ndcgs)), "genre_coverage": float(np.mean(coverages)),
        "genre_bias_ratio": float(np.mean(biases)), "ild": float(np.mean(ilds)), "n_queries": len(test_df),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "evaluation_report.json").write_text(json.dumps(results, indent=2))

    lines = ["# Evaluation Report (Phases 15, 17, 18)\n", f"> {results['OBSERVED_note']}\n",
             "\n| Method | Precision@10 | Recall@10 | NDCG@10 | ILD | Genre Coverage | Genre Bias Ratio |",
             "|---|---|---|---|---|---|---|"]
    for group in ("models", "baselines"):
        for name, m in results[group].items():
            lines.append(f"| {name} | {m['precision_at_10']:.4f} | {m['recall_at_10']:.4f} | "
                         f"{m['ndcg_at_10']:.4f} | {m['ild']:.4f} | {m['genre_coverage']:.4f} | {m['genre_bias_ratio']:.4f} |")
    (OUT_DIR / "evaluation_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return results


if __name__ == "__main__":
    main()
