"""FULL slice-3 study: 24-trial Hyperband real-eval + 12-trial unpruned
ablation into the real lineage DB + reports/slice3-delta.md.

Delta table answers V4 R2 (Optuna delta): pruned-vs-unpruned best
throughput per wall-clock on the REAL eval, plus R1-synthetic vs
real-eval shape comparison. Small-N caveats are recorded in the report.
"""
import optuna

from woulda_coulda.hyperband_baseline import PRUNER_KWARGS
from woulda_coulda.lineage import checkpoint, connect, init_db
from woulda_coulda.real_eval_study import STUDY_NAME, run_real_study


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
        f"seed 123; rungs 1/3/9/27 x10 eps (dev third only)\n"
        f"- pruner kwargs: {PRUNER_KWARGS}\n\n"
        "| run | trials | pruned | best t/s | best cfg | wall s | t/s per min |\n"
        "|---|---|---|---|---|---|\n"
        f"| hyperband-real | 24 | {pruned['n_pruned']} | "
        f"{pruned['best_value']:.0f} | {pruned['best_params']} | "
        f"{pruned['study_wall_secs']:.0f} | "
        f"{pruned['best_value'] / max(pruned['study_wall_secs'], 1) * 60:.0f} |\n"
        f"| noprun-real | 12 | {unpruned['n_pruned']} | "
        f"{unpruned['best_value']:.0f} | {unpruned['best_params']} | "
        f"{unpruned['study_wall_secs']:.0f} | "
        f"{unpruned['best_value'] / max(unpruned['study_wall_secs'], 1) * 60:.0f} |\n\n"
        "R1-synthetic reference (reports/optuna-baseline.md): 120 trials, "
        "95 pruned, best 0.3962 on the synthetic bell — shape comparison "
        "only (different objective/units).\n\n"
        "Caveats: small-N (24/12); throughput varies with machine load; "
        "rung evals include worker startup (honest per-eval cost). No "
        "Optuna-dominance claim beyond this table.\n")
    from pathlib import Path
    out = Path(__file__).resolve().parent.parent / "reports" / "slice3-delta.md"
    out.write_text(rep)
    print(rep)


if __name__ == "__main__":
    main()
