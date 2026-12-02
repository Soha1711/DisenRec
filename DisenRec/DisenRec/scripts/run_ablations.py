"""Phase 16: ablation studies. Runs the full model plus each single-component
ablation (no GRL, no BPR, no reconstruction, no adversarial term) with
everything else held constant (seed=42, same hyperparameters as exp_full).

LIMITATION (Issue H, restated here): single seed per configuration, not a
multi-seed grid -- disclosed, not hidden.
"""
import json
from pathlib import Path

from disenrec.trainer.train import run_training

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments"

CONFIGS = {
    "exp_full": dict(use_grl=True, lambda_adv=1.0, lambda_bpr=1.0, lambda_recon=1.0),
    "exp_no_grl": dict(use_grl=False, lambda_adv=1.0, lambda_bpr=1.0, lambda_recon=1.0),
    "exp_no_bpr": dict(use_grl=True, lambda_adv=1.0, lambda_bpr=0.0, lambda_recon=1.0),
    "exp_no_recon": dict(use_grl=True, lambda_adv=1.0, lambda_bpr=1.0, lambda_recon=0.0),
    "exp_no_adv": dict(use_grl=True, lambda_adv=0.0, lambda_bpr=1.0, lambda_recon=1.0),
    # Pre-existing from an earlier run in this session: GRL-strength sensitivity
    # check (grl_lambda=4.0 instead of 1.0), not re-run here since its
    # checkpoint/history already exist -- see experiments/exp_full_v2/config.json.
    "exp_full_v2": dict(use_grl=True, lambda_adv=1.0, lambda_bpr=1.0, lambda_recon=1.0, grl_lambda=4.0),
}

SHARED = dict(max_epochs=60, patience=8, lr=1e-3, batch_size=64, grl_lambda=1.0, seed=42)


def run_all(skip_existing=("exp_full", "exp_no_grl", "exp_full_v2")):
    log_rows = []
    for name, cfg in CONFIGS.items():
        out_dir = EXP_DIR / name
        if name in skip_existing and (out_dir / "config.json").exists():
            existing = json.loads((out_dir / "config.json").read_text())
            metric = existing.get("best_val_total", existing.get("best_stop_metric"))
            print(f"[skip, already exists] {name}: best_metric={metric:.4f} "
                  f"(best_epoch={existing['best_epoch']})")
            log_rows.append({"experiment": name, **cfg, **existing,
                              "best_val_total": metric, "rerun": False})
            continue
        print(f"[running] {name} :: {cfg}")
        result = run_training(out_dir=out_dir, quiet=True, **SHARED, **cfg)
        row = {"experiment": name, **cfg, "best_epoch": result["best_epoch"],
               "best_val_total": result["best_val"], "rerun": True}
        log_rows.append(row)
        print(f"[done] {name}: best_val={result['best_val']:.4f} (best_epoch={result['best_epoch']})")

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "experiment_log.csv").write_text(
        "experiment,use_grl,lambda_adv,lambda_bpr,lambda_recon,best_epoch,best_val_total,rerun\n" +
        "\n".join(
            f"{r['experiment']},{r['use_grl']},{r['lambda_adv']},{r['lambda_bpr']},{r['lambda_recon']},"
            f"{r['best_epoch']},{r['best_val_total']},{r['rerun']}"
            for r in log_rows
        ) + "\n"
    )
    return log_rows


if __name__ == "__main__":
    rows = run_all()
    print(json.dumps(rows, indent=2, default=str))
