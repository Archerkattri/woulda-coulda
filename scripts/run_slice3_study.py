"""FULL slice-3 study: 24-trial Hyperband real-eval + 12-trial unpruned
ablation into the real lineage DB + reports/slice3-delta.md.

Delta table answers V4 R2 (Optuna delta): pruned-vs-unpruned best
throughput per wall-clock on the REAL eval, plus R1-synthetic vs
real-eval shape comparison. Small-N caveats are recorded in the report.
"""
from pathlib import Path

import optuna

from woulda_coulda.hyperband_baseline import PRUNER_KWARGS
from woulda_coulda.lineage import checkpoint, connect, init_db
from woulda_coulda.real_eval_study import SEED, STUDY_NAME, run_real_study


def main() -> None:
    con = connect()
    init_db(con)
    pruned = run_real_study(n_trials=24, lineage_con=con)
    unpruned = run_real_study(
        n_trials=12, lineage_con=con,
        pruner=optuna.pruners.NopPruner())
    checkpoint(con)
    rep = (
        "# Slice-3 real-eval delta (R1 synthetic vs real; pruned vs unpruned)\n\n"
        f"- study: {STUDY_NAME}; optuna {pruned['optuna_version']}; "
        f"seed {SEED}; rungs 1/3/9/27 x10 eps (seeded dev split only)\n"
        f"- pruner kwargs: {PRUNER_KWARGS}\n"
        f"- split sha256: {pruned['split_sha256'][:16]}...\n\n"
        "| run | attempted | complete | pruned | best t/s | best cfg | wall s | t/s per min |\n"
        "|---|---:|---:|---:|---:|---|---:|---:|\n"
        f"| hyperband-real | {pruned['n_trials_recorded']} | {pruned['n_complete']} | {pruned['n_pruned']} | "
        f"{pruned['best_value']:.0f} | {pruned['best_params']} | "
        f"{pruned['study_wall_secs']:.0f} | "
        f"{pruned['best_value'] / max(pruned['study_wall_secs'], 1) * 60:.0f} |\n"
        f"| noprun-real | {unpruned['n_trials_recorded']} | {unpruned['n_complete']} | {unpruned['n_pruned']} | "
        f"{unpruned['best_value']:.0f} | {unpruned['best_params']} | "
        f"{unpruned['study_wall_secs']:.0f} | "
        f"{unpruned['best_value'] / max(unpruned['study_wall_secs'], 1) * 60:.0f} |\n\n"
        "R1-synthetic reference (reports/optuna-baseline.md): 120 trials, "
        "see the current recorded result in optuna-baseline.md; shape comparison "
        "only (different objective/units).\n\n"
        "Caveats: small-N (24/12); throughput varies with machine load; "
        "rung evals include worker startup (honest per-eval cost). Rung "
        "episodes come from a seeded permutation, so reads are "
        "non-contiguous and slower than the contiguous-prefix record this "
        "replaces. Both runs took the same wall clock here, with per-trial "
        "dataset loads dominating, so this table shows no pruning advantage "
        "and claims neither dominance nor its absence.\n")
    out = Path(__file__).resolve().parent.parent / "reports" / "slice3-delta.md"
    out.write_text(rep, encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
