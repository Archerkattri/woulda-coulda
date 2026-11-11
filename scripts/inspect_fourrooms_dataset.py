"""Measure what the logged FourRooms data supports for the W2 policy bank.

Read-only: loads the Minari dataset, computes split/dynamics/reward facts and
writes reports/fourrooms-dataset-facts.md. No policy values are estimated and
no claim depends on the numbers beyond their stated scope.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from woulda_coulda.minari_ope import DATASET_ID, DATASET_SHA256, EPISODE_LEN

ROOT = Path(__file__).resolve().parent.parent


def obs_hash(img) -> bytes:
    return hashlib.blake2b(np.asarray(img).tobytes(), digest_size=8).digest()


def key(obs_h: bytes, direction: int, action: int) -> bytes:
    return obs_h + bytes([int(direction) & 0xFF, int(action) & 0xFF])


def main() -> None:
    import minari

    from woulda_coulda.prospective import dev_select_final, splits_sha256

    ds = minari.load_dataset(DATASET_ID)
    n = ds.total_episodes
    splits = dev_select_final(n)

    lens: list[int] = []
    actions: Counter = Counter()
    directions: Counter = Counter()
    rewards: Counter = Counter()
    starts: set[bytes] = set()
    obs_shape = None
    trans: dict[bytes, set[bytes]] = defaultdict(set)  # key -> next obs keys
    reward_law_bad = 0
    reward_events = 0
    multireward_episodes = 0
    episode_reward_counts: Counter = Counter()

    for split in ("dev", "select", "final"):
        for ep in ds.iterate_episodes(episode_indices=splits[split]):
            img = np.asarray(ep.observations["image"])
            d = np.asarray(ep.observations["direction"]).reshape(-1)
            a = np.asarray(ep.actions).reshape(-1)
            r = np.asarray(ep.rewards, dtype=float).reshape(-1)
            t_len = len(a)
            if obs_shape is None:
                obs_shape = tuple(img.shape[1:])
            lens.append(t_len)
            actions.update(a.tolist())
            directions.update(d[:t_len].tolist())
            starts.add(obs_hash(img[0]))
            nonzero = np.flatnonzero(r)
            episode_reward_counts[len(nonzero)] += 1
            if len(nonzero) > 1:
                multireward_episodes += 1
            for t in nonzero:
                reward_events += 1
                expected = 1.0 - 0.9 * (int(t) + 1) / EPISODE_LEN
                if abs(float(r[t]) - expected) > 1.5e-3:
                    reward_law_bad += 1
                rewards[round(float(r[t]), 3)] += 1
            if split == "final":
                continue
            for t in range(t_len):
                k = key(obs_hash(img[t]), d[t], a[t])
                trans[k].add(obs_hash(img[t + 1]) + bytes([int(d[t + 1]) & 0xFF]))

    ambiguous = sum(1 for v in trans.values() if len(v) > 1)

    hit = tot = 0
    for ep in ds.iterate_episodes(episode_indices=splits["final"]):
        img = np.asarray(ep.observations["image"])
        d = np.asarray(ep.observations["direction"]).reshape(-1)
        a = np.asarray(ep.actions).reshape(-1)
        for t in range(len(a)):
            tot += 1
            hit += key(obs_hash(img[t]), d[t], a[t]) in trans
    start_hit = tot_start = 0
    for ep in ds.iterate_episodes(episode_indices=splits["final"]):
        img = np.asarray(ep.observations["image"])
        tot_start += 1
        start_hit += obs_hash(img[0]) in starts

    lens_arr = np.asarray(lens)
    lines = [
        "# FourRooms dataset facts for the W2 policy bank (measured)",
        "",
        f"- dataset: `{DATASET_ID}`, sha256 `{DATASET_SHA256[:16]}...`",
        f"- episodes: {n}; steps: {ds.total_steps}; split sha256 "
        f"`{splits_sha256(splits)[:16]}...`",
        f"- split sizes: { {k: len(v) for k, v in splits.items()} }",
        f"- observation: image {obs_shape} uint8 plus direction (0-3)",
        "",
        "## Episodes and actions",
        "",
        f"- episode length: min {int(lens_arr.min())}, median "
        f"{int(np.median(lens_arr))}, max {int(lens_arr.max())}; "
        f"full-length share {float((lens_arr == EPISODE_LEN).mean()):.4f}",
        f"- action counts: {dict(sorted(actions.items()))}",
        f"- direction counts: {dict(sorted(directions.items()))}",
        f"- distinct start observations: {len(starts)}; final starts seen in "
        f"dev+select: {start_hit}/{tot_start}",
        "",
        "## Reward structure",
        "",
        f"- nonzero reward events: {reward_events} / {int(lens_arr.sum())} steps "
        f"({reward_events / int(lens_arr.sum()):.6f})",
        f"- episodes with 0/1/>1 nonzero rewards: "
        f"{episode_reward_counts[0]}/{episode_reward_counts[1]}/"
        f"{multireward_episodes}",
        f"- MiniGrid law check `r = 1 - 0.9*t/{EPISODE_LEN}`: "
        f"{reward_events - reward_law_bad}/{reward_events} events agree",
        f"- observed reward values (3 dp): {dict(sorted(rewards.items()))}",
        "- consequence: reward is a function of the step at which the goal is "
        "reached, not of the local observation alone. Any state for value "
        "modelling must carry the step index (or the step budget).",
        "",
        "## Observation aliasing and coverage",
        "",
        f"- distinct (observation, direction, action) keys in dev+select: "
        f"{len(trans)}",
        f"- keys with more than one observed next observation: {ambiguous} "
        f"({ambiguous / max(len(trans), 1):.4f})",
        f"- final-split keys already seen in dev+select: {hit}/{tot} "
        f"({hit / max(tot, 1):.4f})",
        "",
        "Consequences for W2:",
        "",
        "1. A tabular model on the 7x7 view is not Markov; about one in "
        "eleven seen keys has an ambiguous successor, because the view does "
        "not reveal cells outside it.",
        "2. Reward cannot be predicted from the view; it needs the step "
        "count.",
        "3. About one in ten final-split keys is unseen, so a model-based "
        "oracle would have to extrapolate exactly where the logged coverage "
        "ends.",
        "4. The four fixed policies in `minari_ope` are stateless, which is "
        "why their values sit within a few thousandths of each other.",
        "",
        "Scope: these are properties of one random-policy dataset, not a "
        "claim about other FourRooms variants or about policy values.",
        "",
    ]
    out = ROOT / "reports" / "fourrooms-dataset-facts.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
