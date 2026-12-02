"""Phase 13: disentanglement verification. Trains an INDEPENDENT genre probe
(logistic regression, not the model's own adversarial classifier) on frozen
z_mood embeddings from held-out test tracks. If GRL is working, the probe's
test accuracy on the GRL model's z_mood should be lower than on the no-GRL
model's z_mood (which should sit close to the model's own internal
predictions, since nothing discourages genre info there)."""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from disenrec.dataset.feature_pipeline import load_catalog, apply_scaler, FEATURE_COLS
from disenrec.dataset.splitter import stratified_split
from disenrec.models.disenrec import DisenRec
from disenrec.trainer.train import GENRE_TO_IDX

ROOT = Path(__file__).resolve().parents[2]


def extract_z_mood(exp_dir: Path, use_grl: bool):
    scaler = json.loads((exp_dir / "scaler.json").read_text())
    config = json.loads((exp_dir / "config.json").read_text())
    seed = config["seed"]

    df = load_catalog()
    train_df, val_df, test_df = stratified_split(df, seed=seed)

    model = DisenRec(input_dim=len(FEATURE_COLS), num_genres=2, use_grl=use_grl)
    model.load_state_dict(torch.load(exp_dir / "best_model.pt", weights_only=True))
    model.eval()

    def embed(split_df):
        x = apply_scaler(split_df, scaler)
        with torch.no_grad():
            out = model(torch.tensor(x, dtype=torch.float32))
        y = np.array([GENRE_TO_IDX[g] for g in split_df.genre_top])
        return out["z_mood"].numpy(), y

    z_train, y_train = embed(train_df)
    z_test, y_test = embed(test_df)
    return z_train, y_train, z_test, y_test, config


def probe_accuracy(z_train, y_train, z_test, y_test) -> float:
    clf = LogisticRegression(max_iter=1000)
    clf.fit(z_train, y_train)
    preds = clf.predict(z_test)
    return accuracy_score(y_test, preds)


def majority_class_baseline(y_test) -> float:
    majority = np.bincount(y_test).argmax()
    return accuracy_score(y_test, np.full_like(y_test, majority))


def _run():
    z_tr_full, y_tr_full, z_te_full, y_te_full, cfg_full = extract_z_mood(ROOT / "experiments" / "exp_full", use_grl=True)
    z_tr_ng, y_tr_ng, z_te_ng, y_te_ng, cfg_ng = extract_z_mood(ROOT / "experiments" / "exp_no_grl", use_grl=False)

    acc_full = probe_accuracy(z_tr_full, y_tr_full, z_te_full, y_te_full)
    acc_no_grl = probe_accuracy(z_tr_ng, y_tr_ng, z_te_ng, y_te_ng)
    baseline = majority_class_baseline(y_te_full)

    report = {
        "OBSERVED_genre_probe_accuracy_with_GRL": acc_full,
        "OBSERVED_genre_probe_accuracy_without_GRL": acc_no_grl,
        "majority_class_baseline_accuracy": baseline,
        "EXPECTED": "acc_with_GRL should be lower than acc_without_GRL if disentanglement is working",
        "n_test_tracks": len(y_te_full),
        "with_grl_config": cfg_full,
        "without_grl_config": cfg_ng,
    }
    out_path = ROOT / "outputs" / "reports" / "disentanglement_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    _run()
