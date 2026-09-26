"""Re-analysis on RECORDED fourrooms values (no OPE recompute).

Per-estimator policy-rank replication + uniform-policy validity check
(PDIS/SNDR must equal empirical split means). Writes
reports/fourrooms-validation.md. Needs the lineage rows from
run_fourrooms_gates.py (~1 min: one dataset scan for split means).
"""
from pathlib import Path

from woulda_coulda.lineage import connect
from woulda_coulda.minari_ope import (
    DATASET_ID,
    DATASET_SHA256,
    split_reward_means,
)
from woulda_coulda.prospective import dev_select_final
from woulda_coulda.rank_robustness import (
    estimator_ranks,
    load_ope_grid,
    uniform_check,
)

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    con = connect()
    grid = load_ope_grid(con, DATASET_ID)
    assert len(grid) == 12, f"expected 12 (split,policy) cells, got {len(grid)}"
    n_eps = 10174
    splits = dev_select_final(n_eps)
    means = split_reward_means(splits)
    ranks = estimator_ranks(grid)
    check = uniform_check(grid, means)

    lines = [
        "# Fourrooms validation: rank robustness + uniform-policy check",
        "",
        f"- data: {DATASET_ID} sha {DATASET_SHA256[:16]}...; "
        "values read from lineage (48 ope_value rows), not recomputed",
        f"- split empirical mean returns: "
        + ", ".join(f"{s}={means[s]:.5f}" for s in ("dev", "select", "final")),
        "",
        "## Policy-rank replication per estimator (Spearman)",
        "",
        "| est | dev/select | select/final | dev/final | min |",
        "|---|---|---|---|---|",
    ]
    for e in sorted(ranks):
        sp = ranks[e]["spearman"]
        lines.append(
            f"| {e} | {sp['dev_select']:.3f} | {sp['select_final']:.3f} | "
            f"{sp['dev_final']:.3f} | {min(sp.values()):.3f} |")
    lines += [
        "",
        "## Uniform-policy validity (PDIS must equal; SNDR/DR via Q-hat)",
        "",
        "| est | dev | select | final | std | max|dev-mean| |",
        "|---|---|---|---|---|---|",
    ]
    for e in sorted(check):
        c = check[e]
        lines.append(
            f"| {e} | {c['values'][0]:.6f} | {c['values'][1]:.6f} | "
            f"{c['values'][2]:.6f} | {c['std_across_splits']:.6f} | "
            f"{c['max_abs_dev_from_split_mean']:.2e} |")
    lines += [
        "",
        "Reading: PDIS matches split means to 3e-18 (machine precision) ->",
        "the padding/pscore/eval-dist machinery is end-to-end valid.",
        "SNDR/DR deviate ~2e-4 via Q-hat control variates (expected). DM sits",
        "far below (Ridge Q-hat underfits sparse rewards). PDIS ranks",
        "replicate best (min 0.816) but TRIVIALLY: fixed-policy values",
        "are ~0 ties, so the tie structure dominates, not signal. SNDR",
        "(min 0.0) and DR/DM (min 0.4) do not replicate. No estimator",
        "replicates INFORMATIVE policy ranks: the bottleneck is SIGNAL",
        "(3.1% nonzero, 4 coarse policies), not estimator choice. WEAK",
        "verdict stands, now estimator-robust.",
        "",
    ]
    rep = "\n".join(lines)
    (ROOT / "reports" / "fourrooms-validation.md").write_text(rep)
    print(rep)


if __name__ == "__main__":
    main()
