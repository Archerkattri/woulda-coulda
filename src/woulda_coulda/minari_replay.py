"""Minari-fed sharded replay (slice 2).

Workers load the dataset independently (HDF5, read-only) and iterate only
their episode shard via `iterate_episodes`; the parent aggregates and is
the only SQLite writer. Never materializes all episodes.
"""
from __future__ import annotations

import multiprocessing as mp


def shard_indices(n_episodes: int, n_shards: int, shard: int) -> list[int]:
    assert 0 <= shard < n_shards and n_episodes >= 0
    base, extra = divmod(n_episodes, n_shards)
    out, start = [], 0
    for s in range(n_shards):
        stop = start + base + (1 if s < extra else 0)
        if s == shard:
            out = list(range(start, stop))
        start = stop
    return out


def _worker(dataset_id: str, indices: list[int], q: mp.Queue) -> None:
    import minari

    ds = minari.load_dataset(dataset_id)
    transitions, reward_sum = 0, 0.0
    for ep in ds.iterate_episodes(episode_indices=indices):
        transitions += len(ep.rewards)
        reward_sum += float(ep.rewards.sum())
    q.put((len(indices), transitions, reward_sum))


def run_minari_replay(dataset_id: str, n_workers: int = 4) -> dict:
    import minari

    ds = minari.load_dataset(dataset_id)
    n_episodes = ds.total_episodes
    shards = [shard_indices(n_episodes, n_workers, s) for s in range(n_workers)]
    q: mp.Queue = mp.Queue()
    procs = [mp.Process(target=_worker, args=(dataset_id, sh, q)) for sh in shards]
    for p in procs:
        p.start()
    episodes, transitions, reward_sum = 0, 0, 0.0
    for _ in procs:
        e, t, r = q.get()
        episodes += e
        transitions += t
        reward_sum += r
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"minari worker exitcode={p.exitcode}")
    return {
        "dataset_id": dataset_id,
        "episodes": episodes,
        "transitions": transitions,
        "reward_sum": reward_sum,
        "expected_episodes": n_episodes,
        "expected_steps": ds.total_steps,
    }
