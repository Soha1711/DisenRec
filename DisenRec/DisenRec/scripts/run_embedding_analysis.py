"""Phases 12 (embedding analysis) and 13 (disentanglement verification),
extended to all experiments now that Phase 16 produced more than one
with/without-GRL pair. Reuses disenrec.evaluation.disentanglement's
extraction and probing code (unchanged) rather than reimplementing it.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from disenrec.evaluation.disentanglement import extract_z_mood, probe_accuracy, majority_class_baseline

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments"
FIG_DIR = ROOT / "outputs" / "figures"
REPORT_PATH = ROOT / "outputs" / "reports" / "disentanglement_report.json"

EXPERIMENTS = {
    "exp_full": True, "exp_no_grl": False, "exp_no_bpr": True,
    "exp_no_recon": True, "exp_no_adv": True, "exp_full_v2": True,
}


def main():
    report = {"EXPECTED": "Higher effective GRL pressure should lower genre-probe "
                          "accuracy on z_mood, trading it for reduced genre bias "
                          "(see evaluation_report.md).",
              "per_experiment": {}}
    baseline = None
    cache = {}

    for name, use_grl in EXPERIMENTS.items():
        exp_dir = EXP_DIR / name
        if not (exp_dir / "best_model.pt").exists():
            continue
        z_tr, y_tr, z_te, y_te, cfg = extract_z_mood(exp_dir, use_grl=use_grl)
        cache[name] = (z_tr, y_tr, z_te, y_te)
        acc = probe_accuracy(z_tr, y_tr, z_te, y_te)
        if baseline is None:
            baseline = majority_class_baseline(y_te)
        report["per_experiment"][name] = {
            "OBSERVED_genre_probe_accuracy_on_z_mood": acc,
            "grl_lambda": cfg.get("grl_lambda", 1.0) if use_grl else None,
            "use_grl": use_grl,
            "n_test_tracks": len(y_te),
        }
    report["majority_class_baseline_accuracy"] = baseline

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    # Phase 12: PCA figure of z_mood colored by genre, full vs no_grl vs v2
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, name in zip(axes, ["exp_no_grl", "exp_full", "exp_full_v2"]):
        if name not in cache:
            continue
        _, _, z_te, y_te = cache[name]
        coords = PCA(n_components=2, random_state=42).fit_transform(z_te)
        for cls, label in [(0, "Hip-Hop"), (1, "Rock")]:
            mask = y_te == cls
            ax.scatter(coords[mask, 0], coords[mask, 1], s=8, alpha=0.6, label=label)
        ax.set_title(f"{name} (z_mood, PCA)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "zmood_pca_by_grl_strength.png", dpi=120)
    print(f"Saved figure: {FIG_DIR / 'zmood_pca_by_grl_strength.png'}")
    return report


if __name__ == "__main__":
    main()
