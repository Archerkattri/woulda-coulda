"""Minari-fed sharded replay (slice 2; slice 3 adds subsets + timing).

Workers load the dataset independently (HDF5, read-only) and iterate only
their episode shard via `iterate_episodes`; the parent aggregates and is
the only SQLite writer. Never materializes all episodes.
"""
from __future__ import annotations

import gc
import multiprocessing as mp
import queue
import time

DATASET_ID = "D4RL/antmaze/umaze-v2"
# fork keeps HDF5 reads cheap on Linux; spawn is the only portable fallback
# (Windows/macOS default). Chosen explicitly so the context is declared,
# not inherited from the interpreter default.
CONTEXT = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
# Pinned + hash-asserted by tests/test_minari_pick.py::test_umaze_size_and_hash.
UMAZE_V2_SHA256 = "68eadf8a02f42ec4eec0f3b5ee29317051feb36d93ce629fff702b34159ed669"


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


def _collect_worker_results(
    procs,
    q,
    deadline: float,
    *,
    label: str = "worker",
    timeout_secs: float | None = None,
) -> list:
    """Join first (one global deadline), then drain; never block on the queue.

    Extracted from `run_minari_replay` so the crash/timeout path can be
    tested on spawn platforms, where a worker target cannot be
    monkeypatched from the parent. Raises instead of hanging when a worker
    dies, exits non-zero, or never reports.
    """
    for p in procs:
        p.join(timeout=max(0.0, deadline - time.time()))
    results = []
    while True:
        try:
            results.append(q.get_nowait())
        except queue.Empty:
            break
    if any(p.is_alive() for p in procs):
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=30)
        suffix = (
            f" (>{timeout_secs:g}s global deadline)"
            if timeout_secs is not None
            else " past the global deadline"
        )
        raise TimeoutError(f"{label} hung{suffix}")
    for p in procs:
        if p.exitcode != 0:
            raise RuntimeError(f"{label} exitcode={p.exitcode}")
    if len(results) != len(procs):
        raise RuntimeError(
            f"{label} result shortfall: {len(results)}/{len(procs)}")
    return results


def run_minari_replay(
    dataset_id: str,
    n_workers: int = 4,
    episode_indices: list[int] | None = None,
    timeout_secs: float = 600.0,
) -> dict:
    """Replay `episode_indices` (default: all) sharded over workers.

    Returns full-pass keys (episodes/transitions/reward_sum/expected_*)
    plus wall_secs + trans_per_sec. Timing includes worker startup, so it
    is the honest per-eval cost for HPO rung budgets.
    """
    import minari

    ds = minari.load_dataset(dataset_id)
    n_episodes = ds.total_episodes
    total_steps = ds.total_steps
    idx = list(range(n_episodes)) if episode_indices is None else list(episode_indices)
    # Fork + inherited HDF5 handles is fragile: drop the parent handle
    # before spawning (children load independently, read-only).
    del ds
    gc.collect()
    shards = [
        [idx[i] for i in shard_indices(len(idx), n_workers, s)]
        for s in range(n_workers)
    ]
    ctx = mp.get_context(CONTEXT)
    q: mp.Queue = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(dataset_id, sh, q)) for sh in shards]
    t0 = time.time()
    deadline = t0 + timeout_secs
    for p in procs:
        p.start()
    # Failure gate: join FIRST (bounded by one global deadline), then drain.
    # Blocking q.get() before join hangs forever if a worker crashes before
    # put(). Safe here: payloads are tiny tuples (no pipe-buffer deadlock).
    results = _collect_worker_results(
        procs, q, deadline, label="minari worker", timeout_secs=timeout_secs
    )
    wall = time.time() - t0
    episodes, transitions, reward_sum = 0, 0, 0.0
    for e, t, r in results:
        episodes += e
        transitions += t
        reward_sum += r
    return {
        "dataset_id": dataset_id,
        "episodes": episodes,
        "transitions": transitions,
        "reward_sum": reward_sum,
        "expected_episodes": n_episodes,
        "expected_steps": total_steps,
        "n_workers": n_workers,
        "wall_secs": wall,
        "trans_per_sec": transitions / wall if wall > 0 else 0.0,
    }
