"""Phase 19: explainability. Reports WHICH raw acoustic features a query and
a recommended track are closest on, and the latent cosine similarity that
drove the recommendation. Deliberately does NOT assign human/semantic labels
to z_mood's 32 dimensions -- nothing here was experimentally shown to
correspond to a specific meaning, so claiming one would violate the
no-fabrication rule (Phase 19 instructions)."""
import numpy as np


def explain_recommendation(query_raw: np.ndarray, rec_raw: np.ndarray, feature_names: list,
                            latent_similarity: float) -> dict:
    """query_raw/rec_raw: 1D arrays of the 8 raw (unstandardized) Echo Nest
    features for the two tracks. Returns the features they are most and
    least alike on, by absolute difference (smaller = more similar)."""
    diffs = np.abs(query_raw - rec_raw)
    order = np.argsort(diffs)
    return {
        "z_mood_cosine_similarity": float(latent_similarity),
        "most_similar_features": [
            {"feature": feature_names[i], "abs_difference": float(diffs[i])}
            for i in order[:3]
        ],
        "least_similar_features": [
            {"feature": feature_names[i], "abs_difference": float(diffs[i])}
            for i in order[-3:][::-1]
        ],
        "LIMITATION": "This explains similarity in observable acoustic-feature "
                      "space, not what z_mood's 32 latent dimensions individually "
                      "encode -- that was not experimentally probed.",
    }


def _demo():
    names = ["acousticness", "danceability", "energy", "instrumentalness",
             "liveness", "speechiness", "tempo", "valence"]
    q = np.array([0.1, 0.8, 0.7, 0.0, 0.2, 0.05, 120.0, 0.6])
    r = np.array([0.12, 0.79, 0.65, 0.02, 0.25, 0.06, 121.0, 0.55])
    out = explain_recommendation(q, r, names, latent_similarity=0.93)
    assert out["most_similar_features"][0]["abs_difference"] <= out["least_similar_features"][0]["abs_difference"]
    print("explain_recommendation OK:", out["most_similar_features"][0]["feature"],
          "most similar; tempo diff handled at its own scale:", abs(q[6] - r[6]))


if __name__ == "__main__":
    _demo()
