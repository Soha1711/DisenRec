"""Phase 3: data quality validation.

LIMITATION (assumption register Issue I): no raw audio files are present in
this environment, so audio-level checks (corruption, duration, sample rate,
channels, clipping, DC offset, silence) cannot be run -- there is nothing to
open. This module validates what actually exists: the merged Echo Nest
feature table. Every threshold below is labeled by kind, per the master
prompt's Section 34 requirement not to present engineering thresholds as
research facts.
"""
import json
from pathlib import Path

import numpy as np

from disenrec.dataset.feature_pipeline import load_catalog, FEATURE_COLS

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "reports"

# ENGINEERING THRESHOLD (not a research requirement): features are already
# min-max-like Echo Nest scores in [0,1] except tempo (BPM); an "outlier" is
# flagged at >4 std from the training-fit mean, a common but arbitrary rule
# of thumb, not something any source document specifies.
OUTLIER_STD_THRESHOLD = 4.0


def check_quality() -> dict:
    df = load_catalog()  # already deduplicated / NaN-dropped by feature_pipeline
    x = df[FEATURE_COLS].to_numpy(dtype=float)

    report = {
        "SCOPE_LIMITATION": "No raw audio files present in this environment (Issue I); "
                            "audio-level checks (corruption, duration, sample rate, channels, "
                            "clipping, silence, DC offset) were not run -- there is no audio to check. "
                            "This report covers only the tabular Echo Nest feature data.",
        "n_rows_after_feature_pipeline_cleaning": len(df),
        "ENGINEERING_CHECK_nan_count": int(np.isnan(x).sum()),
        "ENGINEERING_CHECK_inf_count": int(np.isinf(x).sum()),
        "RESEARCH_REQUIREMENT_duplicate_track_ids": int(df["track_id"].duplicated().sum()),
        "per_feature": {},
    }

    for i, col in enumerate(FEATURE_COLS):
        vals = x[:, i]
        mean, std = vals.mean(), vals.std()
        z = np.abs((vals - mean) / (std if std > 0 else 1.0))
        n_outliers = int((z > OUTLIER_STD_THRESHOLD).sum())
        report["per_feature"][col] = {
            "min": float(vals.min()), "max": float(vals.max()),
            "mean": float(mean), "std": float(std),
            f"ENGINEERING_CHECK_outliers_beyond_{OUTLIER_STD_THRESHOLD}std": n_outliers,
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "data_quality_report.json").write_text(json.dumps(report, indent=2))
    lines = ["# Data Quality Report (Phase 3)\n", f"> {report['SCOPE_LIMITATION']}\n"]
    for k, v in report.items():
        if k not in ("SCOPE_LIMITATION", "per_feature"):
            lines.append(f"- **{k}**: {v}")
    lines.append("\n## Per-feature\n")
    for col, stats in report["per_feature"].items():
        lines.append(f"- **{col}**: {stats}")
    (OUT_DIR / "data_quality_report.md").write_text("\n".join(lines) + "\n")
    return report


def _demo():
    r = check_quality()
    assert r["ENGINEERING_CHECK_nan_count"] == 0
    assert r["ENGINEERING_CHECK_inf_count"] == 0
    print("quality check OK:", r["n_rows_after_feature_pipeline_cleaning"], "rows, 0 NaN/Inf")


if __name__ == "__main__":
    _demo()
