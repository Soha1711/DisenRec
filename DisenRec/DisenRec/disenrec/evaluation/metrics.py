"""Precision@10, Recall@10, NDCG@10, Genre Coverage, Genre Bias Ratio.

Relevance definition (spec Section 29, disclosed limitation): with no real
user feedback, relevance(query, candidate) = 1 if candidate is among the
query's k=10 nearest neighbors in RAW acoustic-feature space (the 8
standardized Echo Nest features), 0 otherwise. This is an acoustic-
similarity proxy for "would plausibly be enjoyed together" -- deliberately
NOT genre membership, so a genre-biased recommender does not automatically
score well.
"""
import numpy as np


def relevance_sets(raw_features: np.ndarray, k: int = 10) -> dict:
    """For each row i, the set of its k nearest neighbors by raw acoustic
    features (excluding itself). Returns {i: set(neighbor indices)}."""
    n = raw_features.shape[0]
    diffs = raw_features[:, None, :] - raw_features[None, :, :]
    dist = np.linalg.norm(diffs, axis=-1)
    np.fill_diagonal(dist, np.inf)
    neighbors = {}
    for i in range(n):
        order = np.argsort(dist[i])[:k]
        neighbors[i] = set(order.tolist())
    return neighbors


def precision_recall_ndcg_at_k(ranked_indices: list, relevant: set, k: int = 10):
    topk = ranked_indices[:k]
    hits = [1 if idx in relevant else 0 for idx in topk]
    precision = sum(hits) / k
    recall = sum(hits) / max(len(relevant), 1)
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    ideal_hits = sorted(hits, reverse=True)
    idcg = sum(h / np.log2(i + 2) for i, h in enumerate(ideal_hits))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return precision, recall, ndcg


def genre_coverage(recommended_genres: list, all_genres: set) -> float:
    return len(set(recommended_genres)) / max(len(all_genres), 1)


def genre_bias_ratio(recommended_genres: list, query_genre) -> float:
    """Fraction of recommendations sharing the query's genre. 1.0 = fully
    genre-locked (bad, the exact failure mode DisenRec targets); lower is
    more genre-diverse."""
    if not recommended_genres:
        return 0.0
    same = sum(1 for g in recommended_genres if g == query_genre)
    return same / len(recommended_genres)


def intra_list_diversity(recommended_genres: list) -> float:
    """ILD, per the pitch deck's own definition: 'average pairwise genre
    distance in top-10 list'. With only categorical genre labels available
    (no continuous acoustic-distance ground truth was specified for this
    metric), distance(genre_i, genre_j) = 1 if different, 0 if same -- the
    standard binary/categorical ILD. Higher = more genre-diverse list.
    0.0 for a list of <2 items (no pairs to compare)."""
    n = len(recommended_genres)
    if n < 2:
        return 0.0
    diffs = sum(1 for i in range(n) for j in range(i + 1, n)
                if recommended_genres[i] != recommended_genres[j])
    n_pairs = n * (n - 1) // 2
    return diffs / n_pairs


def _demo():
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(50, 8))
    rel = relevance_sets(feats, k=10)
    ranked = list(range(50))
    p, r, n = precision_recall_ndcg_at_k(ranked, rel[0], k=10)
    assert 0 <= p <= 1 and 0 <= r <= 1 and 0 <= n <= 1
    cov = genre_coverage(["Rock", "Rock", "Hip-Hop"], {"Rock", "Hip-Hop"})
    assert cov == 1.0
    bias = genre_bias_ratio(["Rock", "Rock", "Hip-Hop"], "Rock")
    assert abs(bias - 2 / 3) < 1e-9
    ild_mixed = intra_list_diversity(["Rock", "Rock", "Hip-Hop"])
    assert abs(ild_mixed - 2 / 3) < 1e-9  # 2 of 3 pairs differ
    ild_pure = intra_list_diversity(["Rock", "Rock", "Rock"])
    assert ild_pure == 0.0
    print("metrics OK: precision", p, "recall", r, "ndcg", n, "coverage", cov, "bias", bias, "ild", ild_mixed)


if __name__ == "__main__":
    _demo()
