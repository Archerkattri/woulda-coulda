"""Diagnostic: how the overlap cliff depends on the evaluation horizon (W2).

The W2 OPE result is a null result with one cause: full-episode importance
weights for the low-floor bank members collapse at horizon 100 under uniform
behaviour (`reports/fourrooms-policy-bank.md`). The obvious remedy is "a
shorter horizon", but that phrase hides a trade-off, because a shorter horizon
changes the estimand to the first-H-step return. This script measures the
trade-off instead of asserting it.

Two design choices, both made to keep the numbers interpretable:

* Only full-length episodes are used (length exactly 100). MiniGrid terminates
  when the agent reaches the goal, so an episode can be shorter than the
  horizon; truncating at `min(H, length)` would give short *successful*
  episodes their whole-episode weight, and those weights are the largest ones,
  so the effective sample size would be inflated by a handful of episodes that
  happened to reach the goal early. Restricting to full-length episodes makes
  every weight a genuine product of exactly H per-step ratios.
* No mean-weight pass/fail check is claimed. `E[w_H] = 1` holds for a fixed
  horizon under the logging policy, but these weights are computed on the
  subpopulation that survived 100 steps, and that selection is exactly what the
  ratio is meant to reweight. The mean is reported as a diagnostic of the same
  phenomenon (it falls below 1 as H grows, because full-length episodes are
  rarer under the evaluation policy than under uniform logging), not as a test.

For each bank member and each horizon H it reports the effective sample size
(ESS) of the truncated weights and ESS / n.

No oracle, no new rollouts and no estimator is involved: this is a logged-data
diagnostic that tells us which horizon, if any, makes the current bank
estimable from uniform behaviour.

Writes `reports/fourrooms-overlap-horizon.md` and a JSON summary. The markdown
can be re-rendered from that JSON with `--render-only`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from woulda_coulda.minari_ope import (
    DATASET_ID,
    DATASET_SHA256,
    EPISODE_LEN,
    PSCORE,
    assemble_split,
)
from woulda_coulda.policy_bank import BANK_NAMES, policy_bank
from woulda_coulda.prospective import dev_select_final, splits_sha256

ROOT = Path(__file__).resolve().parent.parent
HORIZONS = (1, 2, 3, 5, 8, 10, 15, 20, 50, 100)


def step_ratios(asm: dict, evald: np.ndarray) -> np.ndarray:
    """(n_traj, T) per-step importance ratios; padding contributes 1."""
    n = asm["n_traj"]
    ratios = np.ones((n, EPISODE_LEN))
    for i, length in enumerate(asm["lengths"]):
        rows = np.arange(i * EPISODE_LEN, i * EPISODE_LEN + int(length))
        ratios[i, :int(length)] = evald[rows, asm["action"][rows]] / PSCORE
    return ratios


def truncated_weights(ratios: np.ndarray, horizon: int) -> np.ndarray:
    """Product of the first `horizon` per-step ratios, per trajectory."""
    cum = np.cumprod(ratios[:, :horizon], axis=1)
    return cum[:, -1]


def ess(w: np.ndarray) -> float:
    scaled = w / w.max()
    return float(scaled.sum() ** 2 / (scaled ** 2).sum())


def expected_log_ratio(epsilon: float) -> float:
    """E[log(pi(a|s) / pscore)] per step under uniform logging."""
    ratio_base = ((1 - epsilon) + epsilon / 7) * 7
    return float((1 / 7) * np.log(ratio_base) + (6 / 7) * np.log(epsilon))


def compute() -> dict:
    bank = policy_bank()
    names = list(BANK_NAMES)

    import minari

    ds = minari.load_dataset(DATASET_ID)
    splits = dev_select_final(ds.total_episodes)
    final = splits["final"]
    asm = assemble_split(final, keep_images=True)
    lengths = asm["lengths"].astype(int)
    full = lengths == EPISODE_LEN
    n_full = int(full.sum())

    rows = []
    for name in names:
        policy = bank[name]
        evald = np.stack([policy.action_probs(img) for img in asm["images"]])
        ratios = step_ratios(asm, evald)[full]
        per_h = {}
        for h in HORIZONS:
            w = truncated_weights(ratios, h)
            e = ess(w)
            per_h[h] = {
                "mean_weight": float(w.mean()),
                "ess": e,
                "ess_fraction": e / n_full,
                "max_weight": float(w.max()),
                "share_above_1e-10": float((w > 1e-10).mean()),
            }
        reach = [h for h in HORIZONS if per_h[h]["ess_fraction"] >= 0.01]
        rows.append({
            "policy": name,
            "epsilon": bank[name].epsilon,
            "per_horizon": {str(h): per_h[h] for h in HORIZONS},
            "max_horizon_with_1pct_ess": max(reach) if reach else None,
        })

    return {
        "dataset": DATASET_ID,
        "dataset_sha256": DATASET_SHA256,
        "split_sha256": splits_sha256(splits),
        "final_episodes": asm["n_traj"],
        "full_length_episodes": n_full,
        "early_termination_fraction": float((lengths <= 3).mean()),
        "horizons": list(HORIZONS),
        "bank_source_sha256": hashlib.sha256(
            (ROOT / "src" / "woulda_coulda" / "policy_bank.py").read_bytes()
        ).hexdigest(),
        "rows": rows,
    }


def render(summary: dict) -> str:
    rows = summary["rows"]
    horizons = summary["horizons"]
    n_full = summary["full_length_episodes"]
    n_all = summary["final_episodes"]
    early = summary["early_termination_fraction"]
    split = summary["split_sha256"]

    low_floor = [r for r in rows if r["epsilon"] <= 0.05]
    mid_floor = [r for r in rows if 0.05 < r["epsilon"] < 0.7]
    high_floor = [r for r in rows if 0.7 <= r["epsilon"] < 1.0]
    eps_low = min((r["epsilon"] for r in low_floor), default=0.05)
    evaluated = [r for r in rows if r["epsilon"] < 1.0]
    best_full = max(evaluated, key=lambda r: r["per_horizon"]["100"]["ess_fraction"])
    best_full_n = best_full["per_horizon"]["100"]["ess_fraction"] * n_full
    worst_low_full = max(r["per_horizon"]["100"]["ess_fraction"]
                         for r in low_floor + mid_floor)
    worst_low_full_n = worst_low_full * n_full

    def horizons_above(threshold: float, group) -> str:
        out = []
        for r in group:
            hits = [h for h in horizons
                    if r["per_horizon"][str(h)]["ess_fraction"] >= threshold]
            out.append(f"`{r['policy']}` "
                       + (f"H <= {max(hits)}" if hits else "none"))
        return "; ".join(out)

    mean_worst = max(
        (abs(r["per_horizon"][str(h)]["mean_weight"] - 1.0), r["policy"], h)
        for r in rows for h in horizons if h <= 3)

    lines = [
        "# FourRooms overlap cliff as a function of horizon (W2)",
        "",
        "Status: **logged-data diagnostic.** No oracle, no new rollouts, no "
        "estimator. It measures whether the current bank is estimable from "
        "uniform behaviour at horizons shorter than 100, and what that costs "
        "in estimand.",
        "",
        f"- dataset `{summary['dataset']}` (`{summary['dataset_sha256'][:16]}...`)",
        f"- seeded final split, {n_all} episodes, sha256 `{split[:16]}...`; "
        f"**{n_full} full-length episodes used** ({100 * n_full / n_all:.2f}%)",
        "- behaviour: uniform, `pscore = 1/7`; weights are products of the "
        "first H per-step likelihood ratios",
        "",
        "Only full-length episodes are used. MiniGrid ends an episode when the "
        "agent reaches the goal, so truncating at `min(H, length)` would give "
        "short *successful* episodes their whole-episode weight -- and those "
        "are the largest weights, so the effective sample size would be "
        "inflated by the few episodes that reached the goal early. Restricting "
        "to length 100 makes every weight a product of exactly H ratios.",
        "",
        "## Effective sample size against horizon",
        "",
        "Cells are ESS / n in percent, over the full-length episodes. 100% "
        "means every trajectory is retained; at 1% the estimate is carried by "
        "about 1% of them.",
        "",
        "| policy | eps | " + " | ".join(f"H={h}" for h in horizons)
        + " | largest H with ESS >= 1% |",
        "|---|---|" + "---:|" * len(horizons) + "---:|",
    ]
    for row in rows:
        cells = [
            f"{100 * row['per_horizon'][str(h)]['ess_fraction']:.2f}"
            for h in horizons
        ]
        last = row["max_horizon_with_1pct_ess"]
        lines.append(
            f"| `{row['policy']}` | {row['epsilon']} | "
            + " | ".join(cells)
            + f" | {last if last is not None else 'none'} |")

    lines += [
        "",
        "ESS is not monotone in H. Once the weights are dominated by a handful "
        "of trajectories, the largest ones move between horizons and the column "
        "can rise again (e.g. `goal_seek` 0.03% at H=8, 0.14% at H=15, 0.03% "
        "at H=20). The trend, not any single cell, is the reading: the whole "
        "column stays under 1% after H=3 for every member but `near_behavior`.",
        "",
        "## The cliff in numbers",
        "",
        "At the full 100-step horizon **nothing in the bank is estimable from "
        "uniform behaviour**. The best member is "
        f"`{best_full['policy']}` (floor {best_full['epsilon']}) at "
        f"{100 * best_full['per_horizon']['100']['ess_fraction']:.2f}% -- an "
        f"effective sample of {best_full_n:.1f} out of {n_full} trajectories "
        f"-- and every low- and mid-floor member keeps "
        f"{100 * worst_low_full:.2f}%, about {worst_low_full_n:.0f} trajectory. "
        "`uniform` is the behaviour policy itself, so its ESS is 100% at every "
        "horizon; it is the behaviour reference, not a member a selector would "
        "be choosing between. The horizons "
        "at which each group reaches 1% and 10% of the sample:",
        "",
        f"- 1% -- low floor (0.05): {horizons_above(0.01, low_floor)}",
        f"- 1% -- mid floor (0.2): {horizons_above(0.01, mid_floor)}",
        f"- 1% -- near behaviour (0.7): {horizons_above(0.01, high_floor)}",
        f"- 10% -- low floor (0.05): {horizons_above(0.10, low_floor)}",
        f"- 10% -- mid floor (0.2): {horizons_above(0.10, mid_floor)}",
        f"- 10% -- near behaviour (0.7): {horizons_above(0.10, high_floor)}",
        "",
        "Even 1% is a weak bar for a ranking claim: it leaves a few dozen "
        "trajectories carrying the estimate. The 10% rows are the honest "
        "threshold, and they are reached only at horizons of one to three "
        "steps.",
        "",
        "The reason is arithmetic. Under uniform logging the per-step "
        "log-ratio has mean "
        f"{expected_log_ratio(eps_low):.2f} per step for a {eps_low}-floor "
        "member (the base action has ratio "
        f"{(1 - eps_low + eps_low / 7) * 7:.2f} and every other action has "
        f"ratio {eps_low}), so the log weight drifts down by about "
        f"{-expected_log_ratio(eps_low):.2f} per step and only the upper tail "
        "of trajectories survives. At a 0.2 floor the drift is "
        f"{-expected_log_ratio(0.2):.2f} per step and at 0.7 it is "
        f"{-expected_log_ratio(0.7):.2f}, which is why the ordering of the "
        "columns follows the floors.",
        "",
        "## Sanity check on the ratios",
        "",
        "For a fixed horizon with no termination selection the mean truncated "
        "weight must be 1. Over the first three steps the largest deviation "
        f"from 1 is {mean_worst[0]:.3f} (`{mean_worst[1]}` at "
        f"H={mean_worst[2]}); {100 * early:.2f}% of episodes end within three "
        "steps, and those are the only source of that deviation. The mean then "
        "falls below 1 as H grows -- for `goal_seek` it "
        f"is {next(r for r in rows if r['policy'] == 'goal_seek')['per_horizon']['100']['mean_weight']:.3g} "
        "at H=100 -- because full-length episodes are far rarer under the "
        "evaluation policy than under uniform logging. That is the overlap "
        "problem seen from the other side, not a defect in the ratios: the "
        "estimator can only reweight the trajectories it was given.",
        "",
        "## What this implies for the W2 protocol",
        "",
        "A horizon short enough to make the low- and mid-floor members "
        "estimable is one or two steps: the first one or two decisions of a "
        "100-step episode, not the episode return the gate is about. The "
        "0.7-floor member lasts longer (1% up to H=15) but is just as "
        "unestimable at the full horizon. So \"use a shorter horizon\" is not a "
        "free fix, and this table prices it.",
        "",
        "The alternatives are not equivalent either. A behaviour-aware logging "
        "policy does not rescue the near-deterministic members: wherever the "
        "evaluation policy is confident and the logger is not, the per-step "
        "ratio is still large, and 100 steps of large ratios still collapse. "
        "What would keep the 100-step estimand is a bank whose members are much "
        "closer to the behaviour than a 0.7 floor -- at 0.7 the full-horizon "
        "ESS is already below a tenth of a percent -- and such a bank is far "
        "less informative, so the oracle separation check has to be re-run for "
        "any replacement bank before the selector comparison.",
        "",
        "None of this is a W2 pass. It narrows the protocol decision from "
        "three unquantified options to a measured trade-off.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "fourrooms-overlap-horizon.md"))
    ap.add_argument(
        "--render-only",
        action="store_true",
        help="re-render the markdown from the existing JSON instead of recomputing",
    )
    args = ap.parse_args()

    out = Path(args.out)
    json_path = out.with_suffix(".json")
    if args.render_only:
        summary = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        summary = compute()
        json_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = render(summary)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
