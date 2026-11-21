"""Pairwise logged data for the W2 gate, with its acceptance checks.

The 19 November protocol (docs/W2-POLICY-BANK.md section 5e) replaced the
single-dataset mixture with pairwise logs. For each declared pair `(A, B)` two
episode sets are generated in the pinned simulator, one logged by `A` and one
by `B`. Both members are estimated from both logs, so each pair contributes
four directed cells. The pair set is fixed here, before generation:

    goal_seek / wall_follow_left
    perturbed_goal_seek / wall_follow_right

Those are the two symmetric pairs the pilot measured above 10% ESS. The
selection used the ESS criterion only; no oracle value was consulted, and this
script uses none either.

The acceptance checks in this artifact are the ones the protocol requires
before any estimator comparison:

1. Every directed cell keeps at least 10% of its episodes: ESS / n >= 0.10,
   with the full-episode weight defined exactly by the bank's `pi(a|s)`.
2. The plumbing check: with target equal to logger every weight is 1, so the
   importance-weighted mean must reproduce the logger's own empirical mean
   return exactly.

Generation is deterministic: reset seeds are `base + index` (common across
loggers, as in the oracle), the action stream is `default_rng(base + 7919)`,
and the episode arrays are hashed. Re-running with the same seed reproduces
the artifact byte for byte, so no large dataset needs to be committed.

Writes `reports/fourrooms-pairwise-logs.md` and `.json`. The markdown can be
re-rendered from the JSON with `--render-only`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from woulda_coulda.policy_bank import policy_bank

ROOT = Path(__file__).resolve().parent.parent
HORIZON = 100
ESS_THRESHOLD = 0.10

# Declared before generation, in the order they are reported.
PAIRS = [
    ("goal_seek", "wall_follow_left"),
    ("perturbed_goal_seek", "wall_follow_right"),
]


def rollout(env, policy, targets: dict, episodes: int, base_seed: int):
    """Roll out `policy` and accumulate exact target log-probabilities.

    Returns a dict of per-episode arrays. For every target the per-step
    log-probability of the *chosen* action is accumulated, so a target's log
    importance weight is `target_logp - logger_logp` with no further lookup.
    """
    rng = np.random.default_rng(base_seed + 7919)
    logger_logp = np.zeros(episodes)
    target_logp = {name: np.zeros(episodes) for name in targets}
    returns = np.zeros(episodes)
    lengths = np.zeros(episodes, dtype=int)

    for i in range(episodes):
        obs, _ = env.reset(seed=base_seed + i)
        for _ in range(HORIZON):
            image = obs["image"]
            probs = policy.action_probs(image)
            action = int(rng.choice(len(probs), p=probs))
            logger_logp[i] += np.log(probs[action])
            for name, target in targets.items():
                target_logp[name][i] += np.log(target.action_probs(image)[action])
            obs, reward, terminated, truncated, _ = env.step(action)
            returns[i] += float(reward)
            lengths[i] += 1
            if terminated or truncated:
                break

    return {
        "logger_logp": logger_logp,
        "target_logp": target_logp,
        "returns": returns,
        "lengths": lengths,
    }


def ess_from_logw(logw: np.ndarray) -> float:
    """ESS of weights given in log space; scale invariant and overflow-safe."""
    shifted = logw - logw.max()
    w = np.exp(shifted)
    return float(w.sum() ** 2 / np.sum(w ** 2))


def self_normalised_is(logw: np.ndarray, returns: np.ndarray) -> float:
    """SNIS value estimate; equals the plain mean when every weight is 1."""
    shifted = logw - logw.max()
    w = np.exp(shifted)
    return float(np.sum(w * returns) / np.sum(w))


def summarise_cell(left, right, logger, target, data) -> dict:
    logw = data["target_logp"][target] - data["logger_logp"]
    n = len(logw)
    full = data["lengths"] == HORIZON
    ess = ess_from_logw(logw)
    return {
        "pair": f"{left}/{right}",
        "logger": logger,
        "target": target,
        "episodes": n,
        "ess": ess,
        "ess_fraction": ess / n,
        "ess_fraction_full_length": (
            ess_from_logw(logw[full]) / int(full.sum()) if full.any() else None
        ),
        "mean_log_weight": float(logw.mean()),
        "mean_log_weight_per_step": float(
            logw.sum() / max(int(data["lengths"].sum()), 1)),
        "max_log_weight": float(np.exp(logw.max())),
        "snis_value": self_normalised_is(logw, data["returns"]),
        "mean_return": float(data["returns"].mean()),
        "mean_length": float(data["lengths"].mean()),
        "full_length_fraction": float(full.mean()),
    }


def dataset_hash(logs: dict) -> str:
    """Canonical hash over every generated array, in a fixed order."""
    digest = hashlib.sha256()
    for key in sorted(logs):
        data = logs[key]
        digest.update(key.encode())
        for field in ("logger_logp", "returns"):
            digest.update(np.asarray(data[field], dtype=np.float64).tobytes())
        digest.update(np.asarray(data["lengths"], dtype=np.int64).tobytes())
        for name in sorted(data["target_logp"]):
            digest.update(name.encode())
            digest.update(np.asarray(
                data["target_logp"][name], dtype=np.float64).tobytes())
    return digest.hexdigest()


def generate(episodes: int, base_seed: int) -> dict:
    import gymnasium as gym
    import minigrid

    if hasattr(minigrid, "register_minigrid_envs"):
        minigrid.register_minigrid_envs()
    env = gym.make("MiniGrid-FourRooms-v0", max_steps=HORIZON)

    bank = policy_bank()
    logs: dict[str, dict] = {}
    for left, right in PAIRS:
        members = {left: bank[left], right: bank[right]}
        for logger, policy in members.items():
            key = f"{left}|{right}|{logger}"
            logs[key] = rollout(env, policy, members, episodes, base_seed)
            print(f"rollout {key:45s} {episodes} episodes")
    env.close()

    cells = []
    for left, right in PAIRS:
        for logger in (left, right):
            data = logs[f"{left}|{right}|{logger}"]
            for target in (left, right):
                cells.append(summarise_cell(left, right, logger, target, data))

    off_diagonal = [c for c in cells if c["logger"] != c["target"]]
    diagonal = [c for c in cells if c["logger"] == c["target"]]
    failing = [c for c in off_diagonal if c["ess_fraction"] < ESS_THRESHOLD]
    plumbing_error = max(
        abs(c["snis_value"] - c["mean_return"]) for c in diagonal)

    return {
        "simulator": {
            "minigrid": minigrid.__version__,
            "gymnasium": gym.__version__,
            "env_id": "MiniGrid-FourRooms-v0",
            "horizon": HORIZON,
        },
        "protocol": {
            "episodes_per_log": episodes,
            "base_seed": base_seed,
            "seed_rule": "reset seed = base_seed + episode index, common across loggers",
            "action_rng": "default_rng(base_seed + 7919)",
            "pairs": [list(pair) for pair in PAIRS],
            "ess_threshold": ESS_THRESHOLD,
            "weight": "full-episode product of exact pi_target/pi_logger",
        },
        "dataset_sha256": dataset_hash(logs),
        "cells": cells,
        "acceptance": {
            "ess_pass": not failing,
            "failing_cells": [
                {"logger": c["logger"], "target": c["target"],
                 "ess_fraction": c["ess_fraction"]} for c in failing
            ],
            "min_off_diagonal_ess_fraction": min(
                c["ess_fraction"] for c in off_diagonal),
            "plumbing_max_abs_error": plumbing_error,
            "plumbing_pass": plumbing_error <= 1e-12,
        },
    }


def render(summary: dict) -> str:
    proto = summary["protocol"]
    sim = summary["simulator"]
    acc = summary["acceptance"]
    cells = summary["cells"]

    lines = [
        "# W2 pairwise logs: ESS and plumbing acceptance",
        "",
        "Status: **pre-gate acceptance artifact.** No estimator comparison is "
        "reported here. It checks that the pairwise logs declared in "
        "`docs/W2-POLICY-BANK.md` section 5e are estimable before any OPE "
        "number is computed.",
        "",
        f"- simulator `{sim['env_id']}`, minigrid {sim['minigrid']}, "
        f"gymnasium {sim['gymnasium']}, horizon {sim['horizon']}",
        f"- {proto['episodes_per_log']} episodes per log, reset seed "
        f"`{proto['base_seed']} + index` (common across loggers), action RNG "
        f"`{proto['base_seed'] + 7919}`",
        f"- dataset sha256 `{summary['dataset_sha256']}`",
        f"- declared pairs: "
        + ", ".join(f"`{a}`/`{b}`" for a, b in proto["pairs"]),
        "",
        "## Cells",
        "",
        "Each row is one directed cell: episodes logged by `logger`, used to "
        "estimate `target`. ESS / n is the fraction of trajectories that "
        "carry the estimate; the 10% column is the protocol threshold. SNIS "
        "is the self-normalised importance-weighted mean return, reported as "
        "a diagnostic and not used by the gate.",
        "",
        "| pair | logger | target | ESS / n | full-length ESS / n | SNIS | "
        "on-policy mean |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for pair in proto["pairs"]:
        left, right = pair
        label = f"{left}/{right}"
        for cell in cells:
            if cell["pair"] != label:
                continue
            full = cell["ess_fraction_full_length"]
            lines.append(
                f"| `{label}` | `{cell['logger']}` | "
                f"`{cell['target']}` | {cell['ess_fraction']:.3f} | "
                f"{'-' if full is None else f'{full:.3f}'} | "
                f"{cell['snis_value']:.4f} | {cell['mean_return']:.4f} |")

    lines += [
        "",
        "## Acceptance",
        "",
        f"- ESS at or above {proto['ess_threshold']:.2f} in every directed "
        f"cell: **{'pass' if acc['ess_pass'] else 'fail'}** "
        f"(minimum {acc['min_off_diagonal_ess_fraction']:.3f}).",
        f"- Plumbing: with target equal to logger every weight is 1, so the "
        f"weighted mean must equal the empirical mean. Maximum absolute "
        f"error {acc['plumbing_max_abs_error']:.3g}: "
        f"**{'pass' if acc['plumbing_pass'] else 'fail'}**.",
        "",
    ]
    if acc["failing_cells"]:
        lines.append("Failing cells:")
        lines.append("")
        for cell in acc["failing_cells"]:
            lines.append(
                f"- `{cell['logger']}` -> `{cell['target']}` at "
                f"{cell['ess_fraction']:.3f}")
        lines.append("")

    off_cells = [c for c in cells if c["logger"] != c["target"]]
    min_cell = min(off_cells, key=lambda c: c["ess_fraction"])
    max_weight = max(c["max_log_weight"] for c in off_cells)
    thin = next(
        c for c in off_cells
        if c["pair"] == "goal_seek/wall_follow_left"
        and c["logger"] == "goal_seek" and c["target"] == "wall_follow_left")

    lines += [
        "## Reading",
        "",
        "Both pairs are nested fallbacks: `goal_seek` behaves as "
        "`wall_follow_left` when no goal is visible, and "
        "`perturbed_goal_seek` as `wall_follow_right`. The overlap is "
        "structural rather than a property of these particular seeds.",
        "",
        f"The margin is thin, and it is a property of the realised sample. The "
        f"weakest cell is `{min_cell['logger']}` -> `{min_cell['target']}` at "
        f"ESS / n = {min_cell['ess_fraction']:.3f}, about "
        f"{min_cell['ess']:.0f} of {min_cell['episodes']} episodes, and the "
        f"largest single weight in any cell is {max_weight:.0f}. Because ESS "
        "divides by the sum of squared weights, one such episode can hold most "
        "of the sum of squares. The 500-episode pilot "
        "(`reports/fourrooms-behaviour-logging-pilot.md`) measured 0.664 for "
        f"`goal_seek` -> `wall_follow_left`; this 5,000-episode run measures "
        f"{thin['ess_fraction']:.3f} for the same direction. "
        "`reports/fourrooms-pairwise-stability.md` repeats the generation at "
        "six seeds and finds the same mechanism: typical cells near 0.63, with "
        "a collapse driven by a single episode at one seed.",
        "",
        "The declared dataset is still usable -- "
        f"{min_cell['ess']:.0f} effective episodes is enough to estimate a "
        "pair difference -- but the check is noisy, and a different seed could "
        "fail it. The seed was declared before generation, so this result "
        "stands as measured; no seed may be chosen after seeing the check.",
        "",
        "The acceptance check is deliberately about the *data path*, not about "
        "the estimator. It says the four directed cells retain enough "
        "trajectories to be used, and that the weights reproduce the logged "
        "policy's own mean exactly. It says nothing about whether OPE ranks "
        "the pair correctly; that is the gate, and it is not run here.",
        "",
        "## What this does not establish",
        "",
        "- Nothing about the other five bank members. They are outside the "
        "declared pair set, and no table here ranks all nine.",
        "- Nothing about OPE accuracy. SNIS is reported for plumbing, not as "
        "an estimate of the pair difference.",
        "- Nothing about stability across seeds: "
        "`reports/fourrooms-pairwise-stability.md` measures that, and the "
        "answer is that the check is not stable.",
        "- A pass here is a lower bound on difficulty: the pairs are the easy "
        "nested cases, not a representative sample of the bank.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=21000000)
    ap.add_argument(
        "--out",
        default=str(ROOT / "reports" / "fourrooms-pairwise-logs.md"),
    )
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    json_path = out.with_suffix(".json")
    if args.render_only:
        summary = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        summary = generate(args.episodes, args.seed)
        json_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = render(summary)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
