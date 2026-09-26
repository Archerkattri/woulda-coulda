"""Multiprocessing CPU replay harness, slice 1 (synthetic transitions).

Workers compute shards and return aggregates through a Queue; only the
parent writes to SQLite (single-writer pattern). Minari-fed replay builds
on this worker topology in slice 2.
"""
from __future__ import annotations

import multiprocessing as mp
import resource
import time

import numpy as np


def _worker(seed: int, n: int, obs_dim: int, q: mp.Queue) -> None:
    rng = np.random.default_rng(seed)
    obs = rng.standard_normal((n, obs_dim), dtype=np.float32)
    act = rng.standard_normal((n, 8), dtype=np.float32)
    rew = obs[:, :8].sum(axis=1) + 0.1 * rng.standard_normal(n, dtype=np.float32)
    w = 1.0 / (1.0 + np.exp(-rew))  # OPE-weight-shaped arithmetic per transition
    q.put((n, float(w.sum())))


def run_replay(
    n_workers: int = 8,
    transitions_per_worker: int = 200_000,
    obs_dim: int = 64,
    seed: int = 0,
) -> dict:
    q: mp.Queue = mp.Queue()
    procs = [
        mp.Process(target=_worker, args=(seed + i, transitions_per_worker, obs_dim, q))
        for i in range(n_workers)
    ]
    t0 = time.time()
    for p in procs:
        p.start()
    total, wsum = 0, 0.0
    for _ in procs:
        n, w = q.get()
        total += n
        wsum += w
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"replay worker exitcode={p.exitcode}")
    wall = time.time() - t0
    peak_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    return {
        "transitions": total,
        "wall_secs": wall,
        "trans_per_sec": total / wall,
        "checksum": wsum,
        "peak_child_rss_mb": peak_mb,
    }
