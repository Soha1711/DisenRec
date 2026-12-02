"""Genre-based BPR triplets (Assumption Register Issue B): anchor/positive
share genre_top; negative has a different genre_top. No user interaction
data is used or fabricated."""
import numpy as np
import pandas as pd


def make_triplets(df: pd.DataFrame, n_per_anchor: int = 1, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    by_genre = {g: sub.track_id.to_numpy() for g, sub in df.groupby("genre_top")}
    genres = list(by_genre.keys())
    assert len(genres) >= 2, "need at least 2 genres to draw negatives"

    rows = []
    for _, row in df.iterrows():
        anchor_id = row.track_id
        genre = row.genre_top
        same = by_genre[genre]
        same = same[same != anchor_id]
        if len(same) == 0:
            continue
        other_genres = [g for g in genres if g != genre]
        for _ in range(n_per_anchor):
            pos_id = rng.choice(same)
            neg_genre = rng.choice(other_genres)
            neg_id = rng.choice(by_genre[neg_genre])
            rows.append({"anchor": anchor_id, "positive": pos_id, "negative": neg_id})
    return pd.DataFrame(rows)


def _demo():
    from disenrec.dataset.feature_pipeline import load_catalog
    from disenrec.dataset.splitter import stratified_split
    df = load_catalog()
    train, val, test = stratified_split(df)
    triplets = make_triplets(train, n_per_anchor=1)
    assert len(triplets) > 0
    assert (triplets.anchor != triplets.positive).all()
    print(f"triplet_generator OK: {len(triplets)} triplets from {len(train)} anchors")
    triplets.to_csv("data/processed/train_triplets_sample.csv", index=False)


if __name__ == "__main__":
    _demo()
