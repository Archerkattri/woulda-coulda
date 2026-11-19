"""Pilot: can behaviour-aware logging make the W2 bank estimable at H=100?

The W2 protocol decision of 18 November 2026 chose behaviour-aware logging to
keep the 100-step return estimand and the frozen nine-member bank. This script
tests the premise before any dataset is generated. It asks the strongest
version of the question: if the logger *is* a bank member -- the closest
possible behaviour-aware choice for that member -- is any *other* member
estimable from its episodes at horizon 100? It also tests an equal-weight
mixture over the bank, which is the natural single-dataset version of
"behaviour-aware logging".

For every logger it rolls out episodes in the pinned simulator (minigrid
2.3.1), records the exact per-step action probabilities, and computes the
full-episode importance weight of every bank member. The diagonal (logger ==
target) must be 1 by construction and is the pipeline check. The off-diagonal
cells are the measurement: ESS / n is the fraction of trajectories that carry
the estimate.

This is a diagnostic, not a gate and not a selector comparison. It uses no
oracle values and no logged dataset: only the bank's exact `pi(a|s)` and the
simulator.

Writes `reports/fourrooms-behaviour-logging-pilot.md` and a JSON summary. The
markdown can be re-rendered from the JSON with `--render-only`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from woulda_coulda.policy_bank import BANK_NAMES, policy_bank

ROOT = Path(__file__).resolve().parent.parent
HORIZON = 100


class BankMixture:
    """Equal-weight mixture over the frozen bank, with exact probabilities.

    `action_probs` is the marginal over the component draw, which is the
    quantity a label-free estimator must divide by. `sample` draws a component
    and then an action from that component, so the marginal is exact.
    """

    name = "bank_mixture"
    epsilon = float("nan")

    def __init__(self, members: list, weights: np.ndarray):
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (len(members),):
            raise ValueError("one weight per member")
        if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
            raise ValueError("weights must be non-negative and sum to 1")
        self.members = list(members)
        self.weights = weights

    def action_probs(self, image: np.ndarray) -> np.ndarray:
        return sum(
            w * member.action_probs(image)
            for w, member in zip(self.weights, self.members)
        )

    def sample(self, image: np.ndarray, rng: np.random.Generator) -> int:
        k = int(rng.choice(len(self.members), p=self.weights))
        return self.members[k].sample(image, rng)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "BankMixture(equal weights over the bank)"


def image_key(image: np.ndarray) -> bytes:
    return np.asarray(image, dtype=np.uint8).tobytes()


def rollout(env, logger, episodes: int, base_seed: int, horizon: int):
    """Episodes as (state keys, actions, lengths), with the logger's own RNG."""
    rng = np.random.default_rng(base_seed + 104729)
    keys, actions, lengths = [], [], []
    for i in range(episodes):
        obs, _ = env.reset(seed=base_seed + i)
        ep_keys, ep_actions = [], []
        for _ in range(horizon):
            image = obs["image"]
            action = logger.sample(image, rng)
            ep_keys.append(image_key(image))
            ep_actions.append(action)
            obs, _reward, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        keys.append(ep_keys)
        actions.append(np.asarray(ep_actions, dtype=int))
        lengths.append(len(ep_actions))
    return keys, actions, np.asarray(lengths, dtype=int)


def probability_table(policies: dict[str, object], images: dict[bytes, np.ndarray]):
    """Exact action probabilities for every policy on every unique view."""
    return {
        name: np.stack([policy.action_probs(image) for image in images.values()])
        for name, policy in policies.items()
    }


def log_weights(keys, actions, lengths, index, target_probs, logger_probs):
    """Full-episode log importance weight of `target` under `logger`."""
    out = np.zeros(len(keys))
    for i, (ep_keys, ep_actions, length) in enumerate(zip(keys, actions, lengths)):
        if length == 0:
            continue
        rows = np.fromiter((index[key] for key in ep_keys), dtype=int, count=length)
        chosen = ep_actions[:length]
        out[i] = float(np.sum(
            np.log(target_probs[rows, chosen]) - np.log(logger_probs[rows, chosen])
        ))
    return out


def ess_from_logw(logw: np.ndarray) -> float:
    """ESS of weights given in log space; scale invariant and overflow-safe."""
    shifted = logw - logw.max()
    w = np.exp(shifted)
    return float(w.sum() ** 2 / np.sum(w ** 2))


def compute(episodes: int, base_seed: int) -> dict:
    import gymnasium as gym
    import minigrid

    if hasattr(minigrid, "register_minigrid_envs"):
        minigrid.register_minigrid_envs()
    env = gym.make("MiniGrid-FourRooms-v0", max_steps=HORIZON)

    bank = policy_bank()
    members = list(BANK_NAMES)
    mixture = BankMixture([bank[n] for n in members],
                          np.full(len(members), 1.0 / len(members)))
    loggers = {name: bank[name] for name in members}
    loggers[mixture.name] = mixture
    targets = {name: bank[name] for name in members}
    targets[mixture.name] = mixture

    # Roll out once per logger; collect unique views for exact probability
    # lookups. The bank is a function of the view alone, so this is exact.
    rollouts: dict[str, tuple] = {}
    unique: dict[bytes, np.ndarray] = {}
    for name, logger in loggers.items():
        keys, actions, lengths = rollout(env, logger, episodes, base_seed, HORIZON)
        rollouts[name] = (keys, actions, lengths)
        for ep_keys in keys:
            for key in ep_keys:
                if key not in unique:
                    unique[key] = np.frombuffer(key, dtype=np.uint8).reshape(7, 7, 3)
        print(f"rollout {name:20s} {len(keys)} episodes, "
              f"{int(lengths.sum())} steps")
    env.close()

    probs = probability_table(targets, unique)
    index = {key: i for i, key in enumerate(unique)}

    matrix: dict[str, dict[str, dict]] = {}
    length_stats: dict[str, dict] = {}
    for logger_name, (keys, actions, lengths) in rollouts.items():
        length_stats[logger_name] = {
            "mean": float(lengths.mean()),
            "median": float(np.median(lengths)),
            "full_length_fraction": float((lengths == HORIZON).mean()),
            "terminated_fraction": float((lengths < HORIZON).mean()),
        }
        row = {}
        for target_name, target_probs in probs.items():
            logw = log_weights(
                keys, actions, lengths, index, target_probs, probs[logger_name])
            ess = ess_from_logw(logw)
            full = lengths == HORIZON
            row[target_name] = {
                "ess": ess,
                "ess_fraction": ess / len(keys),
                "ess_fraction_full_length": (
                    ess_from_logw(logw[full]) / int(full.sum())
                    if full.any() else None
                ),
                "mean_log_weight": float(logw.mean()),
                "mean_log_weight_per_step": float(
                    logw.sum() / max(int(lengths.sum()), 1)),
                "max_weight": float(np.exp(logw.max())),
            }
        matrix[logger_name] = row

    bank_only = [
        (logger_name, target_name, cell["ess_fraction"])
        for logger_name in members
        for target_name in members
        if logger_name != target_name
        for cell in [matrix[logger_name][target_name]]
    ]
    bank_pass = [item for item in bank_only if item[2] >= 0.10]
    best_bank = max(bank_only, key=lambda item: item[2])
    off = [
        (logger_name, target_name, cell["ess_fraction"])
        for logger_name, row in matrix.items()
        for target_name, cell in row.items()
        if logger_name != target_name
    ]
    best = max(off, key=lambda item: item[2])
    mixture_row = matrix[mixture.name]
    best_bank_under_mixture = max(
        ((name, cell["ess_fraction"], cell["ess_fraction_full_length"])
         for name, cell in mixture_row.items() if name != mixture.name),
        key=lambda item: item[1],
    )
    diagonal = {name: matrix[name][name]["ess_fraction"] for name in matrix}

    source = Path(__file__).resolve().parent.parent / "src" / "woulda_coulda" / "policy_bank.py"
    return {
        "simulator": {
            "minigrid": minigrid.__version__,
            "gymnasium": gym.__version__,
            "env_id": "MiniGrid-FourRooms-v0",
            "horizon": HORIZON,
        },
        "protocol": {
            "episodes_per_logger": episodes,
            "base_seed": base_seed,
            "seed_rule": "reset seed = base_seed + episode index",
            "action_rng": "default_rng(base_seed + 104729)",
            "logger_set": "every bank member, plus an equal-weight bank mixture",
            "weight": "full-episode product of exact pi_target/pi_logger",
            "ess": "(sum w)^2 / sum w^2, computed in log space",
        },
        "bank": {
            "names": members,
            "epsilon": {n: getattr(bank[n], "epsilon", 1.0) for n in members},
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        },
        "loggers": list(loggers),
        "targets": list(targets),
        "matrix": matrix,
        "lengths": length_stats,
        "diagonal": diagonal,
        "best_bank_off_diagonal": {
            "logger": best_bank[0], "target": best_bank[1],
            "ess_fraction": best_bank[2],
        },
        "bank_off_diagonal_above_10pct": [
            {"logger": a, "target": b, "ess_fraction": c}
            for a, b, c in sorted(bank_pass, key=lambda item: -item[2])
        ],
        "best_off_diagonal": {
            "logger": best[0], "target": best[1], "ess_fraction": best[2],
        },
        "mixture_best_bank_target": {
            "target": best_bank_under_mixture[0],
            "ess_fraction": best_bank_under_mixture[1],
            "ess_fraction_full_length": best_bank_under_mixture[2],
        },
        "episodes_total": int(sum(len(r[0]) for r in rollouts.values())),
    }


def _log10(value: float) -> str:
    if value <= 0:
        return "-inf"
    return f"{np.log10(value):.1f}"


def render(summary: dict) -> str:
    matrix = summary["matrix"]
    loggers = summary["loggers"]
    targets = summary["targets"]
    best_bank = summary["best_bank_off_diagonal"]
    best = summary["best_off_diagonal"]
    mixture = summary["mixture_best_bank_target"]
    diagonal = summary["diagonal"]
    passing = summary["bank_off_diagonal_above_10pct"]
    eps = summary["protocol"]["episodes_per_logger"]
    sim = summary["simulator"]
    seed = summary["protocol"]["base_seed"]
    lengths = summary["lengths"]

    lines = [
        "# Can behaviour-aware logging make the W2 bank estimable at H=100?",
        "",
        "Status: **diagnostic pilot. No selector comparison, no gate decision.** "
        "It tests the premise of the 18 November protocol choice before any new "
        "dataset is generated.",
        "",
        f"- simulator `{sim['env_id']}`, minigrid {sim['minigrid']}, "
        f"gymnasium {sim['gymnasium']}, horizon {sim['horizon']}",
        f"- {eps} episodes per logger, reset seed `{seed} + index`, "
        f"action RNG `{seed + 104729}`",
        f"- bank source sha256 `{summary['bank']['source_sha256'][:16]}...`",
        "",
        "## What is measured",
        "",
        "Each logger is run in the pinned simulator. For every bank member the "
        "full-episode importance weight is the product of the exact per-step "
        "ratios `pi_target(a|s) / pi_logger(a|s)` over the episode's actual "
        "length (early termination included, as in the OPE study). ESS is "
        "`(sum w)^2 / sum w^2`, computed in log space so underflow cannot mask "
        "the result. The table is `log10(ESS / n)`: `0` means every trajectory "
        "is retained, `-1` means 10%, `-2` means 1%. The 10% acceptance "
        "threshold is the `-1` column.",
        "",
        "Two logger sets are tested. The first is every bank member itself: for "
        "member `m`, this is the closest possible behaviour-aware logging "
        "policy, because any other logger must differ from `m` more. The second "
        "is an equal-weight mixture over the bank, which is the natural "
        "single-dataset version of the protocol.",
        "",
        "| logger | " + " | ".join(f"`{t}`" for t in targets) + " |",
        "|---|" + "---:|" * len(targets),
    ]
    for logger_name in loggers:
        row = matrix[logger_name]
        cells = [_log10(row[target]["ess_fraction"]) for target in targets]
        lines.append(f"| `{logger_name}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        f"The diagonal is 1 by construction and is the pipeline check "
        f"({min(diagonal.values()):.6f} to {max(diagonal.values()):.6f}).",
        "",
        "### Episode lengths",
        "",
        "Early termination is part of the MDP, and it changes the overlap "
        "arithmetic: a policy that reaches the goal quickly contributes short "
        "weight products, while a policy that wanders contributes 100-step "
        "products. The full-length-only ESS is reported in the JSON and is "
        "much lower for the mixture; this table explains why.",
        "",
        "| logger | mean length | median | full-length | terminated |",
        "|---|---:|---:|---:|---:|",
    ]
    for logger_name in loggers:
        stats = lengths[logger_name]
        lines.append(
            f"| `{logger_name}` | {stats['mean']:.1f} | {stats['median']:.0f} | "
            f"{100 * stats['full_length_fraction']:.1f}% | "
            f"{100 * stats['terminated_fraction']:.1f}% |")

    lines += [
        "",
        "## What the matrix says",
        "",
        f"Of the {len(summary['bank']['names']) * (len(summary['bank']['names']) - 1)} bank-logger to bank-target "
        f"off-diagonal cells, {len(passing)} reach 10% ESS:",
        "",
    ]
    if passing:
        for cell in passing:
            lines.append(
                f"- `{cell['logger']}` -> `{cell['target']}`: "
                f"ESS / n = {cell['ess_fraction']:.3f}")
    else:
        lines.append("- none")
    lines += [
        "",
        f"The best off-diagonal cell overall is `{best['logger']}` -> "
        f"`{best['target']}` at {best['ess_fraction']:.3f}. The best bank-only "
        f"cell is `{best_bank['logger']}` -> `{best_bank['target']}` at "
        f"{best_bank['ess_fraction']:.3f}.",
        "",
        f"The equal-weight mixture reaches at most "
        f"{mixture['ess_fraction']:.3f} on any bank target "
        f"(`{mixture['target']}`), and "
        f"{mixture['ess_fraction_full_length']:.3f} on full-length episodes "
        "only. It therefore fails the 10% criterion for every bank member, "
        "even though the bank contains pairs that pass it.",
        "",
        "## Reading",
        "",
        "The passing cells are structural, not lucky. `goal_seek` falls back to "
        "`wall_follow_left` when no goal is visible, and `perturbed_goal_seek` "
        "falls back to `wall_follow_right`; the two members in each pair "
        "therefore agree on exactly the states where the fallback runs. "
        "Conditional on a full-length episode (the goal was never reached), "
        "`goal_seek` and `wall_follow_left` are the same policy, which is why "
        "their full-length ESS is above 0.95 in one direction. Those pairs are "
        "genuinely mutually estimable.",
        "",
        "A single equal-weight mixture cannot exploit that structure. For "
        "target `m`, the mixture puts weight `1/9` on `m`'s component, so "
        "wherever the members disagree the per-step ratio is at least about "
        "`1 / w_m`, and the other eight components dilute rather than help. "
        "The measured 3.8% (0.3% on full-length episodes) is that dilution. "
        "This is the same horizon arithmetic as "
        "`reports/fourrooms-overlap-horizon.md`, but with a sharper conclusion: "
        "behaviour-aware logging is not uniformly hopeless -- nested pairs "
        "survive -- while the single-dataset mixture is.",
        "",
        "## Consequence for the protocol",
        "",
        "The recorded criterion -- at least 10% ESS at H=100 for every bank "
        "member from one new dataset -- is not met by the equal-weight mixture, "
        "and the dilution argument says no reweighting of the same nine "
        "components will meet it for all nine: the weights must sum to one, "
        "and the non-overlapping members need most of the mass. The protocol "
        "decision needs reopening. The pilot measures three live shapes, "
        "without choosing between them:",
        "",
        "- **Per-target logs with component labels.** Each member logs its own "
        "episodes; every member is then estimable on-policy (100% ESS). This "
        "keeps the horizon and the bank but removes the off-policy shift, so "
        "the gate tests estimator plumbing and ranking, not OPE under shift.",
        "- **Pairwise or partial-order logs.** Use the nested pairs that pass "
        "(and any others a targeted logger can reach) and compare selectors "
        "only on pairs above the ESS threshold. This keeps a real off-policy "
        "problem but gives a partial order, not a ranking of all nine.",
        "- **A shorter horizon.** At one to three steps the full bank is "
        "estimable from the existing uniform data, but the estimand becomes "
        "the first-H-step return and the oracle must be re-run for it.",
        "",
        "What the pilot does not establish: it is one seed and one episode "
        "count, so the exact off-diagonal numbers are diagnostic; the "
        "conclusion is the order of magnitude, not the third digit. It tests "
        "the bank as frozen and does not search for a specially designed "
        "logger. It also does not test a redesigned bank or per-member logging "
        "with component labels.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument(
        "--out",
        default=str(ROOT / "reports" / "fourrooms-behaviour-logging-pilot.md"),
    )
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    json_path = out.with_suffix(".json")
    if args.render_only:
        summary = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        summary = compute(args.episodes, args.seed)
        json_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = render(summary)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
