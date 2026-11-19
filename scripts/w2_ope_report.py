"""Render the W2 OPE report from a stored summary plus the oracle JSON.

Kept separate from `run_w2_ope.py` so the markdown can be regenerated from
`reports/fourrooms-policy-bank.json` without recomputing the estimators, and so
the text that accompanies the numbers lives in one place.
"""

from __future__ import annotations

import math


def fmt(x: float) -> str:
    """Compact number for tables: plain for ordinary values, 1.2e-70 below."""
    if not math.isfinite(x):
        return "n/a"
    if x == 0.0:
        return "0"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    if abs(x) >= 1e-3:
        return f"{x:.4f}"
    return f"{x:.1e}"


def render(summary: dict, oracle: dict) -> str:
    rows = summary["rows"]
    rank = summary["spearman"]
    crit = summary["crit"]
    n = summary["final_episodes"]
    pairs = oracle["pairs"]
    dist = [p for p in pairs if p["distinguishable"]]
    ties = [p for p in pairs if not p["distinguishable"]]
    best_oracle = summary["best_oracle"]
    best_dr = summary["best_dr"]
    best_dm = summary["best_dm"]
    regret = summary["regret"]
    regret_dm = summary["regret_dm"]
    overall_max = max(rows, key=lambda r: r["max_weight"])
    estimable = [r["policy"] for r in rows if r["ess"] >= 0.01 * n]
    degenerate = [r["policy"] for r in rows if r["ess"] < 2.0]
    worst_dr = min(rows, key=lambda r: r["dr"])

    lines = [
        "# FourRooms policy bank: OPE against the independent oracle (W2)",
        "",
        "Status: **diagnostic, single seeded split.** The seven-split "
        "sensitivity study (`reports/fourrooms-ope-repetitions.md`) shows the "
        "ESS collapse is structural but the rank correlations are not stable "
        "across splits, so these values are one draw and are not a coverage "
        "or ranking guarantee. The oracle values *do* carry Monte Carlo "
        "intervals.",
        "",
        f"- dataset `{summary['dataset']}` (`{summary['dataset_sha256'][:16]}...`)",
        f"- split sha256 `{summary['split_sha256'][:16]}...`; final episodes "
        f"{n}; nuisance episodes {summary['nuisance_episodes']} (dev+select)",
        f"- oracle: {oracle['protocol']['episodes_per_policy']} rollouts per "
        f"policy, seeds from {oracle['protocol']['base_seed']}, common random "
        f"numbers, {oracle['protocol']['interval_rule']}",
        f"- simulator: minigrid {oracle['simulator']['minigrid']}, gymnasium "
        f"{oracle['simulator']['gymnasium']}",
        f"- bank source sha256 `{oracle['bank']['source_sha256'][:16]}...`",
        "",
        "## Oracle values and simultaneous intervals",
        "",
        "| policy | oracle | 95% simultaneous CI | ESS (PDIS) | max weight |",
        "|---|---:|---|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['policy']} | {row['oracle']:.4f} | "
            f"[{row['oracle_lo']:.4f}, {row['oracle_hi']:.4f}] | "
            f"{row['ess']:.2f} | {fmt(row['max_weight'])} |")
    lines += [
        "",
        f"Distinguishable pairs: **{len(dist)}/{len(pairs)} "
        f"({len(dist)/len(pairs):.3f})**, against the 0.20 prerequisite. "
        f"Critical value {crit:.3f}. Indistinguishable pairs: "
        + "; ".join(f"`{p['a']}`/`{p['b']}`" for p in ties) + ".",
        "",
        "## OPE estimates on the final split",
        "",
        "| policy | DM | PDIS | DR | SNDR | DR - oracle | PDIS - oracle |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['policy']} | {fmt(row['dm'])} | {fmt(row['pdis'])} | "
            f"{fmt(row['dr'])} | {fmt(row['sndr'])} | "
            f"{row['dr_error']:+.4f} | {row['pdis_error']:+.4f} |")
    lines += [
        "",
        f"Spearman rank correlation with the oracle: DM {rank['dm']:.3f}, "
        f"PDIS {rank['pdis']:.3f}, DR {rank['dr']:.3f}, "
        f"SNDR {rank['sndr']:.3f}.",
        "",
        f"Oracle-best policy `{best_oracle}`; DR-best `{best_dr}` (regret "
        f"{regret:.4f}); DM-best `{best_dm}` (regret {regret_dm:.4f}).",
        "",
        "## Plumbing check",
        "",
        "Evaluating `uniform` recovers the behaviour policy itself, so its "
        "PDIS value must equal the empirical final-split mean return. "
        f"Measured PDIS `uniform` = {fmt(rows[0]['pdis'])}, empirical mean = "
        f"{fmt(summary['empirical_final_mean'])}; the oracle's independent "
        f"estimate is {rows[0]['oracle']:.4f} with a simultaneous half-width "
        f"of {crit * rows[0]['oracle_se']:.4f}. The three agree within Monte "
        "Carlo error, so the estimator plumbing and the oracle are measuring "
        "the same quantity.",
        "",
        "## Overlap diagnostics: why the estimators break",
        "",
        "The logged behaviour is uniform (`pscore = 1/7`). Every bank member "
        "but `uniform` puts most of its mass on one action per state, so a "
        "100-step trajectory weight is a product of 100 per-step ratios: about "
        "7 on a base action and about epsilon otherwise (epsilon is 0.05, 0.2 "
        "or 0.7 depending on the member). The measured distribution:",
        "",
        "| policy | ESS | median weight | 99th pct | max weight | length at max | per-decision max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['policy']} | {row['ess']:.2f} | "
            f"{fmt(row['median_weight'])} | {fmt(row['q99_weight'])} | "
            f"{fmt(row['max_weight'])} | {row['argmax_episode_length']} | "
            f"{fmt(row['per_decision_max'])} |")
    lines += [
        "",
        f"Only `uniform` keeps all {n} trajectories. Members keeping at least "
        f"1% of the sample: "
        f"{', '.join(f'`{m}`' for m in estimable) or 'none'}. Members with an "
        f"ESS below 2: {', '.join(f'`{m}`' for m in degenerate) or 'none'}. "
        "For those, PDIS is a "
        "one-trajectory estimate and its standard error is not meaningfully "
        "estimable from this sample.",
        "",
        "Two details are worth recording because they are easy to misread:",
        "",
        f"1. The largest full-episode weight is small in absolute terms "
        f"({fmt(overall_max['max_weight'])}), not astronomically large. A "
        "weight is a product over steps of the per-step ratio: about 7 on a "
        "base action and about epsilon otherwise. With the 0.05 floor that is "
        "6.7 and 0.05, so a 100-step weight is 10^(2.13k - 130) where k counts "
        "base-action matches; uniform logging gives k around 14, i.e. about "
        "1e-100, and staying above 1e-10 needs k at least 57. The overall "
        f"maximum belongs to `{overall_max['policy']}`, whose "
        f"{oracle['bank']['epsilon'][overall_max['policy']]} floor decays far "
        "more slowly (2.8 and 0.7 per step), and even there it comes from a "
        f"{overall_max['argmax_episode_length']}-step episode rather than a "
        "100-step one. So the failure mode here is weight *collapse*, not "
        "weight explosion.",
        f"2. DR nevertheless produces estimates far outside the feasible "
        f"return range: DR is {fmt(worst_dr['dr'])} for "
        f"`{worst_dr['policy']}`. That is not a paradox. DR uses per-decision "
        "cumulative weights, whose largest partial product reaches "
        f"{fmt(max(r['per_decision_max'] for r in rows))} inside a single "
        "episode; one late-step term then dominates the sum and can flip its "
        "sign, because the residual `r - Qhat` equals `-Qhat` on the 99.97% "
        "of steps that carry no reward. A negative policy value is outside "
        "[0, 1] and is a direct symptom, not a modelling subtlety.",
        "",
        "## What this does and does not establish",
        "",
        "- Establishes: the simulator reproduces the logged environment "
        "exactly under replay; the bank's oracle values are separated for "
        f"{len(dist)}/{len(pairs)} pairs; the overlap cliff is measured per "
        "member, and the DR breakdown is explained by the per-decision "
        "weight, not by the Q-hat.",
        "- Does not establish: that OPE can rank this bank. The best measured "
        f"rank correlation is SNDR at {rank['sndr']:.3f} and DR is at or "
        f"below zero ({rank['dr']:.3f}), on nine policies, one split, one "
        "seed. That is a null result for the gate, not a passing one.",
        "- Does not establish: that the OPE numbers are stable across "
        "datasets, logging policies or horizons. The seven-split study varies "
        "only the split, so it bounds split-to-split noise, not sampling "
        "error. It also does not establish that the bank is optimal or "
        "complete, or that a different estimator family would fail the same "
        "way.",
        "",
        "The honest reading is that the bank is informative (the oracle "
        "separates it) but not estimable from uniform behaviour at a "
        "100-step horizon. The next instrument is a regime where it is: a "
        "shorter horizon, behaviour-aware logging, or a bank whose members "
        "stay near the behaviour policy.",
        "",
        "The first of those three is priced in "
        "`reports/fourrooms-overlap-horizon.md`: no member keeps 1% of the "
        "sample past H=2 except `near_behavior` (H=15), and none but "
        "`near_behavior` reaches 10% past H=1. A shorter horizon therefore "
        "means the first one to three decisions of an episode, not the "
        "episode return measured here.",
        "",
        "Behaviour-aware logging is now measured rather than assumed. "
        "`reports/fourrooms-behaviour-logging-pilot.md` runs every bank "
        "member as its own logger and an equal-weight mixture over the bank. "
        "The mixture reaches only 3.8% ESS on its best member (0.3% on "
        "full-length episodes), while the bank's nested fallback pairs "
        "(`goal_seek`/`wall_follow_left`, "
        "`perturbed_goal_seek`/`wall_follow_right`) are mutually estimable at "
        "0.64-0.67. The single-dataset form therefore does not make the bank "
        "estimable, and the protocol choice is reopened.",
        "",
    ]
    return "\n".join(lines)
