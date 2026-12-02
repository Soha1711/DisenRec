"""80/10/10 stratified split by genre_top, fixed seed, no track_id overlap."""
import numpy as np
import pandas as pd


def stratified_split(df: pd.DataFrame, seed: int = 42, ratios=(0.8, 0.1, 0.1)):
    assert abs(sum(ratios) - 1.0) < 1e-9
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    for genre, group in df.groupby("genre_top"):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)
        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])
        train_idx.extend(idx[:n_train])
        val_idx.extend(idx[n_train:n_train + n_val])
        test_idx.extend(idx[n_train + n_val:])

    train = df.loc[train_idx].reset_index(drop=True)
    val = df.loc[val_idx].reset_index(drop=True)
    test = df.loc[test_idx].reset_index(drop=True)

    # no leakage
    ids_train, ids_val, ids_test = set(train.track_id), set(val.track_id), set(test.track_id)
    assert not (ids_train & ids_val)
    assert not (ids_train & ids_test)
    assert not (ids_val & ids_test)
    return train, val, test


def _demo():
    from disenrec.dataset.feature_pipeline import load_catalog
    df = load_catalog()
    train, val, test = stratified_split(df)
    total = len(train) + len(val) + len(test)
    assert total == len(df)
    print(f"split OK: train={len(train)} val={len(val)} test={len(test)}")
    print("train genre dist:\n", train.genre_top.value_counts(normalize=True))


if __name__ == "__main__":
    _demo()
