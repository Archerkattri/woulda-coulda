"""Run the FULL Optuna baseline (120 trials) into the real lineage DB +
write reports/optuna-baseline.md. V4 R1 closure.
"""
from datetime import datetime, timezone
from pathlib import Path

from woulda_coulda.hyperband_baseline import N_TRIALS_FULL, SEED, run_baseline
from woulda_coulda.lineage import checkpoint, connect, init_db

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    con = connect()
    init_db(con)
    out = run_baseline(n_trials=N_TRIALS_FULL, lineage_con=con)
    checkpoint(con)
    rep = ROOT / "reports" / "optuna-baseline.md"
    rep.parent.mkdir(exist_ok=True)
    rep.write_text(
        "# Optuna HyperbandPruner baseline (R1)\n\n"
        f"- ran_utc: {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n"
        f"- study_name: {out['study_name']} (FIXED)\n"
        f"- optuna_version: {out['optuna_version']}\n"
        f"- seed: {SEED}; n_trials: {out['n_trials']}; rungs: 1/3/9/27\n"
        f"- pruned: {out['n_pruned']}\n"
        f"- best_value: {out['best_value']:.4f}\n"
        f"- best_params: lr={out['best_params']['lr']:.2e} "
        f"depth={out['best_params']['depth']}\n"
        "- objective: deterministic synthetic bell (log10(lr)=-3, depth=4); "
        "real replay_eval plugs into the same rung loop in slice 3.\n")
    print(rep.read_text())


if __name__ == "__main__":
    main()
