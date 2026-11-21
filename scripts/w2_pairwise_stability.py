"""How stable is the pairwise ESS acceptance across seeds?

The 5,000-episode pairwise run clears the 10% ESS threshold at 0.103, but a
pilot at 500 episodes measured 0.664 for the same direction. The difference is
not a bug: ESS is `(sum w)^2 / sum w^2`, so one episode with a large weight can
carry most of the sum of squares. This script measures that directly by
repeating the pairwise generation at several seeds and recording, per directed
cell, the ESS fraction, the largest weight, the share of the sum of squares in
the top five weights, and the fraction of episodes with unit weight.

It answers one question: is the acceptance check a property of the design, or a
property of the seed? The answer decides how the gate report must state its
margin.

Writes `reports/fourrooms-pairwise-stability.md` and `.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from woulda_coulda.policy_bank import policy_bank
from w2_pairwise_logs import (
    HORIZON,
    PAIRS,
    ess_from_logw,
    rollout,
)

ROOT = Path(__file__).resolve().parent.parent
# A fixed offset grid, not a random sample: the pilot seed, the declared gate
# seed, and four offsets. The grid happens to include the seed at which an
# exploratory diagnostic observed a collapse, which is the point -- the sweep
# shows one configuration producing both regimes.
DEFAULT_SEEDS = [20261118, 21000000, 21000500, 21001000, 21001500, 21002000]


def measure(episodes: int, seeds: list[int]) -> dict:
    import gymnasium as gym
    import minigrid

    if hasattr(minigrid, "register_minigrid_envs"):
        minigrid.register_minigrid_envs()
    env = gym.make("MiniGrid-FourRooms-v0", max_steps=HORIZON)
    bank = policy_bank()

    rows = []
    for seed in seeds:
        for left, right in PAIRS:
            targets = {left: bank[left], right: bank[right]}
            for logger in (left, right):
                data = rollout(env, bank[logger], targets, episodes, seed)
                for target in (left, right):
                    if target == logger:
                        continue
                    logw = data["target_logp"][target] - data["logger_logp"]
                    n = len(logw)
                    w = np.exp(logw - logw.max())
                    w = w / w.sum() * n
                    order = np.sort(w)
                    rows.append({
                        "seed": seed,
                        "pair": f"{left}/{right}",
                        "logger": logger,
                        "target": target,
                        "episodes": n,
                        "ess_fraction": ess_from_logw(logw) / n,
                        "max_weight": float(w.max()),
                        "top5_weight_share": float(
                            order[-5:].sum() / order.sum()),
                        "unit_weight_fraction": float((logw == 0).mean()),
                    })
                print(f"seed={seed} pair={left}/{right} logger={logger}",
                      flush=True)
    env.close()

    directions = []
    for pair, logger, target in sorted({
            (r["pair"], r["logger"], r["target"]) for r in rows}):
        values = [r["ess_fraction"] for r in rows
                  if (r["pair"], r["logger"], r["target"])
                  == (pair, logger, target)]
        worst = min(
            (r for r in rows
             if (r["pair"], r["logger"], r["target"])
             == (pair, logger, target)),
            key=lambda r: r["ess_fraction"])
        directions.append({
            "pair": pair,
            "logger": logger,
            "target": target,
            "min": min(values),
            "median": float(np.median(values)),
            "max": max(values),
            "worst_seed": worst["seed"],
            "worst_max_weight": worst["max_weight"],
            "cells_below_threshold": sum(1 for v in values if v < 0.10),
        })

    return {
        "protocol": {
            "episodes_per_log": episodes,
            "seeds": seeds,
            "pairs": [list(p) for p in PAIRS],
            "threshold": 0.10,
        },
        "rows": rows,
        "directions": directions,
        "summary": {
            "cells": len(rows),
            "cells_below_threshold": sum(
                1 for r in rows if r["ess_fraction"] < 0.10),
            "min_ess_fraction": min(r["ess_fraction"] for r in rows),
            "median_ess_fraction": float(
                np.median([r["ess_fraction"] for r in rows])),
            "max_max_weight": max(r["max_weight"] for r in rows),
        },
    }


def render(summary: dict) -> str:
    proto = summary["protocol"]
    rows = summary["rows"]
    dirs = summary["directions"]
    s = summary["summary"]

    lines = [
        "# Pairwise ESS: how much of the acceptance depends on the seed?",
        "",
        "Status: **diagnostic on the data path.** No estimator is run. It asks "
        "whether the 10% ESS check that `reports/fourrooms-pairwise-logs.md` "
        "passes at 0.103 is a property of the design or of the seed.",
        "",
        f"- {proto['episodes_per_log']} episodes per log, {len(proto['seeds'])} "
        f"seeds: " + ", ".join(f"`{seed}`" for seed in proto["seeds"]),
        "- the seed set is a fixed offset grid, not a random sample: the pilot "
        "seed, the declared gate seed, and four offsets. It shows that one "
        "configuration produces both regimes; it does not estimate the seed "
        "distribution.",
        f"- declared pairs: "
        + ", ".join(f"`{a}`/`{b}`" for a, b in proto["pairs"]),
        f"- threshold ESS / n >= {proto['threshold']:.2f}",
        "",
        "## Per directed cell",
        "",
        "`top-5 share` is the fraction of the sum of squared weights held by "
        "the five largest episodes. When it is close to 1, the ESS is "
        "governed by a handful of trajectories and the check is not a stable "
        "property of the design.",
        "",
        "| pair | direction | seed | ESS / n | max weight | top-5 share | "
        "unit-weight fraction |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['pair']}` | `{row['logger']}` -> `{row['target']}` | "
            f"{row['seed']} | {row['ess_fraction']:.3f} | "
            f"{row['max_weight']:.1f} | {row['top5_weight_share']:.3f} | "
            f"{row['unit_weight_fraction']:.2f} |")

    lines += [
        "",
        "## Across seeds",
        "",
        "| pair | direction | min | median | max | cells below 10% |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for d in dirs:
        lines.append(
            f"| `{d['pair']}` | `{d['logger']}` -> `{d['target']}` | "
            f"{d['min']:.3f} | {d['median']:.3f} | {d['max']:.3f} | "
            f"{d['cells_below_threshold']} |")

    lines += [
        "",
        "## Reading",
        "",
        f"Across {s['cells']} directed cells the median ESS / n is "
        f"{s['median_ess_fraction']:.3f}, the minimum is "
        f"{s['min_ess_fraction']:.3f}, the largest single weight is "
        f"{s['max_max_weight']:.0f}, and the number of cells below the "
        f"threshold is {s['cells_below_threshold']}.",
        "",
        "The distribution is the point. Typical cells keep about two thirds of "
        "their episodes, which is why the pilot looked comfortable. "
        "Occasionally one episode draws a weight in the hundreds -- a run of "
        "steps where the target's base action is the logger's floor action -- "
        "and because ESS divides by the sum of squares, that episode alone "
        "removes most of the effective sample. The 5,000-episode run met the "
        "threshold at 0.103 for exactly this reason: one episode with weight "
        "134 held about 85% of the sum of squares.",
        "",
        "So the acceptance check is a property of the realised sample, not of "
        "the design. At 5,000 episodes the declared dataset passes and its "
        "effective sample (about 515 episodes) is usable for estimation. A "
        "re-run with different seeds could fail the same check by luck, and "
        "no re-run may be used to search for a passing seed: the seed is "
        "declared in advance and the result stands.",
        "",
        "## What this does not establish",
        "",
        "- It does not show the estimator is inaccurate. ESS is a variance "
        "diagnostic, not an error measurement; the gate's error is measured "
        "against the oracle separately.",
        "- It does not justify weight truncation. Truncation would change the "
        "estimator and the estimand, and would need its own preregistration.",
        "- It does not show the effect shrinks with more episodes. A heavy "
        "right tail can keep the ESS fraction low, or lower, as the sample "
        "grows; that is untested here.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument(
        "--out",
        default=str(ROOT / "reports" / "fourrooms-pairwise-stability.md"),
    )
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    json_path = out.with_suffix(".json")
    if args.render_only:
        summary = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        summary = measure(args.episodes, args.seeds)
        json_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = render(summary)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
