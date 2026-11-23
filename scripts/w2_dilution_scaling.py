"""Does the dilution shrink with more episodes? A within-dataset trend.

The gate failed because the pooled estimate is dragged toward the fallback
log's own value. The report says more episodes *should* help, because the
estimators are consistent, but that was untested. This measures the trend
inside the declared dataset: regenerate the four logs, check their hash
against the committed one, then recompute the pooled episode-level SNIS at
nested subsamples (500, 1,000, 2,000, 5,000 episodes per log).

Scope, stated plainly:

- This is the **IS component**, episode-level self-normalised IS, not the
  gate's SNDR. It is the component the diagnosis identified as diluted.
- Subsamples are drawn from one dataset at the declared seed. A rising curve
  means the estimate is still moving at 5,000 and more data plausibly helps;
  a flat curve means it does not, within the observed range. Neither is an
  extrapolation to larger n.
- This cannot change the gate verdict. It informs the owner's choice between
  more episodes and a different protocol.

Writes `reports/fourrooms-dilution-scaling.md` and `.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from w2_pairwise_logs import PAIRS, dataset_hash, rollout

ROOT = Path(__file__).resolve().parent.parent
BASE_SEED = 21000000
EPISODES = 5000
SIZES = [500, 1000, 2000, 5000]
DRAWS = 5


def generate(episodes: int, base_seed: int) -> dict:
    import gymnasium as gym
    import minigrid

    from woulda_coulda.policy_bank import policy_bank

    if hasattr(minigrid, "register_minigrid_envs"):
        minigrid.register_minigrid_envs()
    env = gym.make("MiniGrid-FourRooms-v0", max_steps=100)
    bank = policy_bank()

    logs = {}
    for left, right in PAIRS:
        targets = {left: bank[left], right: bank[right]}
        for logger in (left, right):
            key = f"{left}|{right}|{logger}"
            logs[key] = rollout(env, bank[logger], targets, episodes, base_seed)
            print(f"rollout {key}", flush=True)
    env.close()
    return logs


def pooled_snis(log_a: dict, log_b: dict, target: str,
                idx_a: np.ndarray, idx_b: np.ndarray) -> float:
    """Episode-level self-normalised IS over the pooled episodes of both logs."""
    logw = np.concatenate([
        log_a["target_logp"][target][idx_a] - log_a["logger_logp"][idx_a],
        log_b["target_logp"][target][idx_b] - log_b["logger_logp"][idx_b],
    ])
    r = np.concatenate([log_a["returns"][idx_a], log_b["returns"][idx_b]])
    w = np.exp(logw - logw.max())
    return float((w * r).sum() / w.sum())


def compute(episodes: int, base_seed: int) -> dict:
    logs = generate(episodes, base_seed)

    committed = json.loads(
        (ROOT / "reports" / "fourrooms-pairwise-logs.json").read_text(
            encoding="utf-8"))["dataset_sha256"]
    recomputed = dataset_hash(logs)
    if recomputed != committed:
        raise SystemExit(
            f"dataset hash mismatch: recomputed {recomputed}, committed "
            f"{committed}. Refusing to report a trend on a different dataset.")

    rows = []
    for left, right in PAIRS:
        pair = f"{left}/{right}"
        left_log = logs[f"{left}|{right}|{left}"]
        right_log = logs[f"{left}|{right}|{right}"]
        for n in SIZES:
            if n > episodes:
                continue
            # Several seeded draws of n episodes per log, so the trend is not
            # one arbitrary prefix of the stream.
            diffs, left_vals, right_vals = [], [], []
            for draw in range(DRAWS):
                rng = np.random.default_rng(base_seed + 31 * draw + n)
                il = rng.choice(episodes, size=n, replace=False)
                ir = rng.choice(episodes, size=n, replace=False)
                v = {}
                for target in (left, right):
                    # True pooling: one normaliser over both logs' episodes,
                    # which is what the gate's dataset does.
                    v[target] = pooled_snis(
                        left_log, right_log, target, il, ir)
                left_vals.append(v[left])
                right_vals.append(v[right])
                diffs.append(v[left] - v[right])
            rows.append({
                "pair": pair,
                "episodes_per_log": n,
                "difference_mean": float(np.mean(diffs)),
                "difference_sd": float(np.std(diffs, ddof=1)),
                "difference_min": float(np.min(diffs)),
                "difference_max": float(np.max(diffs)),
                "values": {
                    left: float(np.mean(left_vals)),
                    right: float(np.mean(right_vals)),
                },
            })

    oracle = json.loads(
        (ROOT / "reports" / "fourrooms-oracle.json").read_text(encoding="utf-8"))
    opairs = {(p["a"], p["b"]): p for p in oracle["pairs"]}
    for row in rows:
        left, right = row["pair"].split("/")
        o = opairs[(left, right)]
        row["oracle"] = {"diff": o["diff"], "lo": o["lo"], "hi": o["hi"]}

    return {
        "protocol": {
            "episodes_per_log_max": episodes,
            "base_seed": base_seed,
            "sizes": SIZES,
            "draws_per_size": DRAWS,
            "estimator": "episode-level SNIS over the pooled episodes of both "
                         "logs (the IS component of the gate)",
            "subsample": "seeded draws without replacement per log",
        },
        "dataset_sha256": recomputed,
        "rows": rows,
    }


def render(summary: dict) -> str:
    proto = summary["protocol"]
    lines = [
        "# Does the dilution shrink with more episodes?",
        "",
        "Status: **diagnostic.** It measures the trend inside the declared "
        "dataset. It cannot change the gate verdict, which stands as a "
        "failure under the proposed rule.",
        "",
        f"- dataset sha256 `{summary['dataset_sha256']}` (verified against "
        "`reports/fourrooms-pairwise-logs.json` before analysis)",
        f"- sizes: {', '.join(str(s) for s in proto['sizes'])} episodes per "
        f"log, {proto['draws_per_size']} seeded draws per size",
        f"- estimator: {proto['estimator']}",
        "",
        "## Pooled difference against the oracle",
        "",
        "| pair | episodes / log | difference (mean) | sd over draws | "
        "min, max | oracle |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for row in summary["rows"]:
        o = row["oracle"]
        lines.append(
            f"| `{row['pair']}` | {row['episodes_per_log']} | "
            f"{row['difference_mean']:.4f} | {row['difference_sd']:.4f} | "
            f"{row['difference_min']:.4f}, {row['difference_max']:.4f} | "
            f"{o['diff']:.4f} |")

    lines += [
        "",
        "## Reading",
        "",
        "Read each pair as a trend, not a point. If the mean difference moves "
        "toward the oracle as the logs grow, the estimate was still moving at "
        "5,000 and more episodes plausibly helps. If it is flat across the "
        "range, more episodes would not fix the dilution within the observed "
        "range, and the protocol change would have to be structural.",
        "",
        "The spread over draws is reported because a single subsample at a "
        "given size is noisy; the trend is only meaningful if it is larger "
        "than that spread. At the largest size the draws cover the whole log, "
        "so the spread there is zero by construction, not by stability.",
        "",
        "## What this does not establish",
        "",
        "- Not the gate estimator's trend: this is the IS component, not SNDR.",
        "- Not an extrapolation beyond 5,000 episodes per log.",
        "- Not a new gate result, and not a licence to re-run the gate with "
        "more episodes without a new preregistration.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("--seed", type=int, default=BASE_SEED)
    ap.add_argument(
        "--out", default=str(ROOT / "reports" / "fourrooms-dilution-scaling.md"))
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
