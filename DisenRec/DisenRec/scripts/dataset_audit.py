"""Phase 2: dataset forensics. Measures (does not assume) overlap and quality
counts across the metadata sources actually present on disk. Writes
outputs/reports/dataset_audit.json and .md.

NOTE (assumption register Issue I): the fma_small MP3 files that were present
earlier in this project's history are no longer on disk in this environment.
This script reports that honestly (mp3_file_count = 0) rather than reusing
the old, now-unverifiable count.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
META_DIR = ROOT / "data" / "raw" / "metadata"
OUT_DIR = ROOT / "outputs" / "reports"


def audit():
    mp3_files = list((ROOT / "data" / "raw").glob("**/*.mp3"))

    tracks = pd.read_csv(META_DIR / "fma-rock-vs-hiphop.csv")
    tracks["track_id"] = tracks["track_id"].astype(int)

    echonest = json.loads((META_DIR / "echonest-metrics.json").read_text())
    echo_df = pd.DataFrame(echonest)
    echo_df["track_id"] = echo_df["track_id"].astype(int)

    feature_cols = ["acousticness", "danceability", "energy", "instrumentalness",
                     "liveness", "speechiness", "tempo", "valence"]

    mp3_ids = {int(p.stem) for p in mp3_files if p.stem.isdigit()}
    track_ids = set(tracks["track_id"])
    echo_ids = set(echo_df["track_id"])

    merged = tracks.merge(echo_df, on="track_id", how="inner")
    missing_features = merged[feature_cols].isna().any(axis=1).sum()
    missing_genre = merged["genre_top"].isna().sum()
    dup_track_rows = tracks["track_id"].duplicated().sum()
    dup_echo_rows = echo_df["track_id"].duplicated().sum()
    clean = merged.drop_duplicates(subset="track_id").dropna(subset=feature_cols + ["genre_top"])

    report = {
        "DOCUMENTED_expected_scale": "pitch script claims >106,000 songs across 161 genres",
        "mp3_file_count": len(mp3_files),
        "mp3_note": "0 expected: fma_small audio was measured earlier in this project's history but is not present in this environment now (Issue I); not re-assumed here.",
        "track_metadata_rows": len(tracks),
        "echonest_rows": len(echo_df),
        "track_metadata_duplicate_track_id_rows": int(dup_track_rows),
        "echonest_duplicate_track_id_rows": int(dup_echo_rows),
        "metadata_and_echonest_overlap_tracks": len(track_ids & echo_ids),
        "mp3_and_metadata_and_echonest_overlap_tracks": len(mp3_ids & track_ids & echo_ids),
        "genre_distribution_in_overlap": merged["genre_top"].value_counts().to_dict(),
        "rows_missing_one_or_more_features": int(missing_features),
        "rows_missing_genre_label": int(missing_genre),
        "final_clean_catalog_size": len(clean),
        "feature_ranges": {c: {"min": float(clean[c].min()), "max": float(clean[c].max()),
                                "mean": float(clean[c].mean()), "std": float(clean[c].std())}
                           for c in feature_cols},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "dataset_audit.json").write_text(json.dumps(report, indent=2))

    lines = ["# Dataset Audit (Phase 2)\n", "Measured directly from files on disk; see `dataset_audit.json` for full numbers.\n"]
    for k, v in report.items():
        lines.append(f"- **{k}**: {v}")
    (OUT_DIR / "dataset_audit.md").write_text("\n".join(lines) + "\n")

    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    audit()
