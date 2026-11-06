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
from woulda_coulda.prospective import (
    dev_select_final,
    format_rank,
    min_rank,
    splits_sha256,
)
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
        f"- split: seeded whole-episode permutation, sha256 "
        f"{splits_sha256(splits)[:16]}...",
        f"- split empirical mean returns: "
        + ", ".join(f"{s}={means[s]:.5f}" for s in ("dev", "select", "final")),
        "",
        "## Policy-rank replication per estimator (Spearman)",
        "",
        "| est | dev/select | select/final | dev/final | min | undefined | "
        "max tie frac |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in sorted(ranks):
        sp = ranks[e]["spearman"]
        diag = ranks[e].get("rank_diagnostics", {})
        ties = diag.get("tie_fraction", {}) or {}
        lines.append(
            f"| {e} | {format_rank(sp['dev_select'])} | "
            f"{format_rank(sp['select_final'])} | "
            f"{format_rank(sp['dev_final'])} | "
            f"{format_rank(min_rank(sp.values()))} | "
            f"{len(diag.get('undefined_pairs', []))} | "
            f"{format_rank(max(ties.values())) if ties else 'n/a'} |")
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
        "Reading: PDIS must equal the split empirical means to machine",
        "precision (padding/pscore/eval-dist plumbing valid). SNDR/DR",
        "deviate only through the Q-hat control variate; DM sits below both",
        "because a Ridge reward-to-go fit underfits sparse rewards.",
        "",
        "Ranks are reported as `n/a` together with the undefined-pair count:",
        "a split whose values are constant has no identifiable ordering, and",
        "the old helper's 1.0 there was an artifact, not agreement. The",
        "max-tie-fraction column shows how much of a row's agreement can come",
        "from ties rather than signal; PDIS values contain exact zeros for",
        "policies that never reach a goal, so a 1.000 there is not evidence of",
        "an informative ranking.",
        "",
        "The bottleneck in this dataset is SIGNAL (sparse rewards, four",
        "coarse policies), not estimator choice: informative policy ranks",
        "stay weak. The W1/W2 release claim remains engineering-only.",
        "",
    ]
    rep = "\n".join(lines)
    (ROOT / "reports" / "fourrooms-validation.md").write_text(rep, encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
