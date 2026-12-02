"""z_mood cosine similarity -> top-N recommendations, precomputed catalog
embeddings (Phase 14: catalog is NOT recomputed per query)."""
import numpy as np
import torch


class Recommender:
    def __init__(self, model, catalog_track_ids, catalog_features_scaled):
        self.model = model
        self.model.eval()
        self.track_ids = list(catalog_track_ids)
        with torch.no_grad():
            out = model(torch.tensor(catalog_features_scaled, dtype=torch.float32))
        z = out["z_mood"].numpy()
        self.z_catalog = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)  # precomputed, unit-norm

    def recommend(self, query_idx: int, top_n: int = 10):
        q = self.z_catalog[query_idx]
        sims = self.z_catalog @ q
        order = np.argsort(-sims)
        order = [i for i in order if i != query_idx][:top_n]
        return order, sims[order]


def _demo():
    from disenrec.models.disenrec import DisenRec
    model = DisenRec(input_dim=8, num_genres=2)
    feats = np.random.randn(30, 8).astype(np.float32)
    rec = Recommender(model, list(range(30)), feats)
    idxs, sims = rec.recommend(0, top_n=5)
    assert len(idxs) == 5
    assert 0 not in idxs
    print("Recommender OK:", idxs)


if __name__ == "__main__":
    _demo()
