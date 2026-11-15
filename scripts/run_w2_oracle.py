"""Independent oracle evaluation of the FourRooms policy bank (W2).

Rolls each preregistered policy out in the pinned MiniGrid FourRooms
simulator, which was shown to reproduce the logged episodes exactly when
seeded identically and replayed with the logged actions
(`scripts/validate_fourrooms_simulator.py`). Rollout seeds are disjoint from
the dataset seeds, so the oracle shares no episodes with the OPE estimators.

Outputs `reports/fourrooms-oracle.json`: per-episode returns, means, paired
standard errors, and simultaneous 95% intervals from a max-statistic
bootstrap over all policy pairs.

Requires the optional `sim` extra (`minigrid==2.3.1`).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from woulda_coulda.policy_bank import BANK_NAMES, policy_bank

ROOT = Path(__file__).resolve().parent.parent
N_BOOT = 2000


def rollout(env, policy, episodes: int, base_seed: int, horizon: int) -> np.ndarray:
    """Per-episode undiscounted return for one policy."""
    rng = np.random.default_rng(base_seed + 7919)
    returns = np.zeros(episodes)
    for i in range(episodes):
        obs, _ = env.reset(seed=base_seed + i)
        total = 0.0
        for _ in range(horizon):
            action = policy.sample(obs["image"], rng)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        returns[i] = total
    return returns


def max_stat_intervals(returns: np.ndarray, names: list[str]) -> dict:
    """Paired max-statistic bootstrap over all policy pairs.

    `returns` is (n_policies, n_episodes) with common random numbers.
    """
    k, n = returns.shape
    means = returns.mean(axis=1)
    diffs = means[:, None] - means[None, :]
    se = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            se[i, j] = se[j, i] = returns[i].std(ddof=1) / np.sqrt(n) if i == j else (
                (returns[i] - returns[j]).std(ddof=1) / np.sqrt(n)
            )
    rng = np.random.default_rng(20261112)
    max_t = np.zeros(N_BOOT)
    idx = np.arange(n)
    for b in range(N_BOOT):
        take = rng.integers(0, n, n)
        sample = returns[:, take].mean(axis=1)
        stat = 0.0
        for i in range(k):
            for j in range(i + 1, k):
                d = sample[i] - sample[j]
                stat = max(stat, abs(d - diffs[i, j]) / max(se[i, j], 1e-12))
        max_t[b] = stat
    crit = float(np.quantile(max_t, 0.95))
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            half = crit * se[i, j]
            pairs.append({
                "a": names[i], "b": names[j],
                "diff": float(diffs[i, j]),
                "se": float(se[i, j]),
                "lo": float(diffs[i, j] - half),
                "hi": float(diffs[i, j] + half),
                "distinguishable": bool(abs(diffs[i, j]) > half),
            })
    return {
        "means": {name: float(m) for name, m in zip(names, means)},
        "crit": crit,
        "pairs": pairs,
        "n_distinguishable": sum(p["distinguishable"] for p in pairs),
        "n_pairs": len(pairs),
        "distinguishable_fraction": sum(
            p["distinguishable"] for p in pairs) / len(pairs),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--out", default=str(ROOT / "reports" / "fourrooms-oracle.json"))
    args = ap.parse_args()

    import gymnasium as gym
    import minigrid

    if hasattr(minigrid, "register_minigrid_envs"):
        minigrid.register_minigrid_envs()
    env = gym.make("MiniGrid-FourRooms-v0", max_steps=args.horizon)

    bank = policy_bank()
    names = list(BANK_NAMES)
    returns = np.zeros((len(names), args.episodes))
    for k, name in enumerate(names):
        returns[k] = rollout(env, bank[name], args.episodes, args.seed, args.horizon)
        print(f"{name:20s} mean {returns[k].mean():.6f} "
              f"se {returns[k].std(ddof=1)/np.sqrt(args.episodes):.6f}")
    env.close()

    stats = max_stat_intervals(returns, names)
    src = Path(inspect.getsourcefile(policy_bank)).read_bytes()
    out = {
        "dataset": "D4RL/minigrid/fourrooms-random-v0",
        "simulator": {
            "minigrid": minigrid.__version__,
            "gymnasium": gym.__version__,
            "env_id": "MiniGrid-FourRooms-v0",
            "max_steps": args.horizon,
        },
        "bank": {
            "names": names,
            "epsilon": {n: getattr(bank[n], "epsilon", 1.0) for n in names},
            "source_sha256": hashlib.sha256(src).hexdigest(),
        },
        "protocol": {
            "episodes_per_policy": args.episodes,
            "base_seed": args.seed,
            "seed_rule": "reset seed = base_seed + episode index; common across policies",
            "action_rng": "default_rng(base_seed + 7919)",
            "horizon": args.horizon,
            "interval_rule": "paired max-statistic bootstrap, 2000 reps, 95%",
        },
        "returns": np.round(returns, 4).tolist(),
        **stats,
    }
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"crit {stats['crit']:.4f}  distinguishable "
          f"{stats['n_distinguishable']}/{stats['n_pairs']} "
          f"({stats['distinguishable_fraction']:.3f})")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
