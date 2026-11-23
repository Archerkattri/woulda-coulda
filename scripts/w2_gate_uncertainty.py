"""How uncertain is the gate's estimate? A stratified episode bootstrap.

The gate report says nothing about the estimator's own sampling error, and
that omission matters for one of the two proposed fixes: if the 0.025 gap is
bias, a rule that allows for estimator variance will not rescue the gate; if
it is variance, it might.

This measures the uncertainty of the diluted quantity the diagnosis
identified: the pooled episode-level SNIS difference. Episodes are resampled
with replacement *within each log*, so the design's fixed mixture (n episodes
from each logger) is preserved.

Caveats, stated up front:

- This is the IS component, not SNDR. SNDR's Q-hat baseline usually reduces
  variance relative to plain IS, so this is not a variance bound for SNDR.
- The bootstrap cannot invent episodes that were not sampled, so with
  heavy-tailed weights it understates the true uncertainty. Treat the SE as a
  lower bound.
- It cannot change the gate verdict: the rule compares a point estimate to a
  fixed oracle interval.

Writes `reports/fourrooms-gate-uncertainty.md` and `.json`.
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
BOOT = 1000
BOOT_SEED = 770001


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


def log_weights(log: dict, target: str) -> np.ndarray:
    """Per-episode log importance weight, unshifted.

    The shift must be applied once, across both logs, at evaluation time: a
    per-log maximum would rescale the two logs relative to each other and
    change the pooled normaliser.
    """
    return log["target_logp"][target] - log["logger_logp"]


def pooled_value(logw_a, r_a, logw_b, r_b, idx_a, idx_b) -> np.ndarray:
    """Pooled SNIS on (possibly bootstrapped) index arrays, vectorised.

    One shared shift per row keeps the two logs' relative weight intact.
    """
    a = logw_a[idx_a]
    b = logw_b[idx_b]
    ma = a.max(axis=1) if a.shape[1] else np.full(a.shape[0], -np.inf)
    mb = b.max(axis=1) if b.shape[1] else np.full(b.shape[0], -np.inf)
    m = np.maximum(ma, mb)
    wa = np.exp(a - m[:, None])
    wb = np.exp(b - m[:, None])
    ra = r_a[idx_a]
    rb = r_b[idx_b]
    num = (wa * ra).sum(axis=1) + (wb * rb).sum(axis=1)
    den = wa.sum(axis=1) + wb.sum(axis=1)
    return num / den


def compute(episodes: int, base_seed: int, boot: int) -> dict:
    logs = generate(episodes, base_seed)

    committed = json.loads(
        (ROOT / "reports" / "fourrooms-pairwise-logs.json").read_text(
            encoding="utf-8"))["dataset_sha256"]
    recomputed = dataset_hash(logs)
    if recomputed != committed:
        raise SystemExit(
            f"dataset hash mismatch: recomputed {recomputed}, committed "
            f"{committed}. Refusing to bootstrap a different dataset.")

    oracle = json.loads(
        (ROOT / "reports" / "fourrooms-oracle.json").read_text(encoding="utf-8"))
    opairs = {(p["a"], p["b"]): p for p in oracle["pairs"]}

    rng = np.random.default_rng(BOOT_SEED)
    results = []
    for left, right in PAIRS:
        la = logs[f"{left}|{right}|{left}"]
        lb = logs[f"{left}|{right}|{right}"]
        cells = {}
        for name, log in ((left, la), (right, lb)):
            cells[name] = {
                "lw": {t: log_weights(log, t) for t in (left, right)},
                "r": log["returns"],
            }

        # Bootstrap indices: resample each log's episodes with replacement.
        ia = rng.integers(0, episodes, size=(boot, episodes))
        ib = rng.integers(0, episodes, size=(boot, episodes))
        full_a = np.arange(episodes)[None, :]
        full_b = np.arange(episodes)[None, :]

        point, samples = {}, {}
        for t in (left, right):
            lwa = cells[left]["lw"][t]
            lwb = cells[right]["lw"][t]
            ra, rb = cells[left]["r"], cells[right]["r"]
            point[t] = float(pooled_value(
                lwa, ra, lwb, rb, full_a, full_b)[0])
            samples[t] = pooled_value(lwa, ra, lwb, rb, ia, ib)

        diff_point = point[left] - point[right]
        diff_samples = samples[left] - samples[right]
        o = opairs[(left, right)]
        se = float(diff_samples.std(ddof=1))
        results.append({
            "pair": f"{left}/{right}",
            "values": point,
            "difference": diff_point,
            "bootstrap": {
                "reps": boot,
                "se": se,
                "lo": float(np.percentile(diff_samples, 2.5)),
                "hi": float(np.percentile(diff_samples, 97.5)),
            },
            "oracle": {"diff": o["diff"], "se": o["se"],
                       "lo": o["lo"], "hi": o["hi"]},
            "error": diff_point - o["diff"],
            "error_in_bootstrap_se": (diff_point - o["diff"]) / se if se else None,
            "inside_bootstrap_ci": bool(
                np.percentile(diff_samples, 2.5) <= o["diff"]
                <= np.percentile(diff_samples, 97.5)),
        })
        print(f"pair {left}/{right} done", flush=True)

    return {
        "protocol": {
            "episodes_per_log": episodes,
            "base_seed": base_seed,
            "bootstrap_reps": boot,
            "bootstrap_seed": BOOT_SEED,
            "resampling": "episodes within each log, with replacement, "
                          "preserving n per logger",
            "estimator": "pooled episode-level SNIS difference (the IS "
                         "component, not SNDR)",
        },
        "dataset_sha256": recomputed,
        "results": results,
    }


def render(summary: dict) -> str:
    proto = summary["protocol"]
    lines = [
        "# How uncertain is the gate's estimate?",
        "",
        "Status: **diagnostic.** It measures the IS component's sampling error. "
        "It cannot change the gate verdict.",
        "",
        f"- dataset sha256 `{summary['dataset_sha256']}` (verified before "
        "analysis)",
        f"- {proto['episodes_per_log']} episodes per log, "
        f"{proto['bootstrap_reps']} bootstrap reps, "
        f"{proto['resampling']}",
        f"- estimator: {proto['estimator']}",
        "",
        "| pair | difference | bootstrap SE | bootstrap 95% | oracle | error | "
        "error / SE | oracle inside CI |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ]
    for r in summary["results"]:
        b = r["bootstrap"]
        o = r["oracle"]
        lines.append(
            f"| `{r['pair']}` | {r['difference']:.4f} | {b['se']:.4f} | "
            f"[{b['lo']:.4f}, {b['hi']:.4f}] | {o['diff']:.4f} | "
            f"{r['error']:+.4f} | {r['error_in_bootstrap_se']:+.1f} | "
            f"{'yes' if r['inside_bootstrap_ci'] else 'no'} |")

    outside = [r for r in summary["results"] if not r["inside_bootstrap_ci"]]
    if not outside:
        verdict = [
            "The oracle difference lies inside the bootstrap interval for "
            "every pair, so the shortfall is within the estimator's own noise "
            "and the rule, not the protocol, is the binding constraint."]
    elif len(outside) == len(summary["results"]):
        verdict = [
            "**The IS component's shortfall is bias.** The oracle lies outside "
            "the bootstrap interval for every pair: the estimate is precise and "
            "wrong, so a rule widened for estimator uncertainty would still "
            "fail and the protocol is the binding constraint.",
            "",
            "SNDR's shortfall is smaller (0.025 and 0.015, or 4.4 and 4.2 "
            "oracle SEs) and its own sampling error is **not** measured here: "
            "a valid SNDR bootstrap would have to refit the Q-hat in every "
            "resample. The honest statement is narrower for SNDR than for the "
            "IS component: its miss is several oracle SEs, and its own SE "
            "would have to be implausibly large to absorb it."]
    else:
        verdict = [
            f"The oracle difference lies outside the interval for {len(outside)} "
            f"of {len(summary['results'])} pairs; read the table per pair."]

    lines += [
        "",
        "## Reading",
        "",
        *verdict,
        "",
        "The question this settles: is the gate's shortfall bias or variance? "
        "A wide interval that contains the oracle means the shortfall is "
        "within the estimator's own noise; an interval that excludes it means "
        "the estimator is precise but wrong.",
        "",
        "## Caveats",
        "",
        "- This is the IS component, not SNDR. The Q-hat baseline usually "
        "reduces variance, so this is not an upper bound on SNDR's error.",
        "- A bootstrap cannot invent unseen episodes, so with heavy-tailed "
        "weights it understates uncertainty. Read the SE as a lower bound.",
        "- The gate rule compares a point estimate to a fixed interval, so "
        "nothing here reopens the verdict.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("--seed", type=int, default=BASE_SEED)
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument(
        "--out", default=str(ROOT / "reports" / "fourrooms-gate-uncertainty.md"))
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    json_path = out.with_suffix(".json")
    if args.render_only:
        summary = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        summary = compute(args.episodes, args.seed, args.boot)
        json_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = render(summary)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
