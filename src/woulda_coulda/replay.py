"""Multiprocessing CPU replay harness, slice 1 (synthetic transitions).

Workers compute shards and return aggregates through a Queue; only the
parent writes to SQLite (single-writer pattern). Minari-fed replay builds
on this worker topology in slice 2.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import resource
import time

import numpy as np


def _peak_rss_mb() -> float:
    # VmHWM from /proc is the only per-process truthful peak: ru_maxrss is
    # inherited across fork (spawn included: fork+exec preserves the
    # parent's watermark), and RUSAGE_CHILDREN is a process-lifetime max
    # over every child's lineage. Both over-report after heavy parents.
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _worker(seed: int, n: int, obs_dim: int, q: mp.Queue) -> None:
    rng = np.random.default_rng(seed)
    obs = rng.standard_normal((n, obs_dim), dtype=np.float32)
    act = rng.standard_normal((n, 8), dtype=np.float32)
    rew = obs[:, :8].sum(axis=1) + 0.1 * rng.standard_normal(n, dtype=np.float32)
    w = 1.0 / (1.0 + np.exp(-rew))  # OPE-weight-shaped arithmetic per transition
    q.put((n, float(w.sum()), _peak_rss_mb()))


def run_replay(
    n_workers: int = 8,
    transitions_per_worker: int = 200_000,
    obs_dim: int = 64,
    seed: int = 0,
) -> dict:
    # Spawn (not fork): workers must not inherit the parent's bulk memory
    # (e.g. Minari datasets held while replaying). Forked workers were
    # observed at 352 MB child RSS in-suite vs <256 MB solo.
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(seed + i, transitions_per_worker, obs_dim, q))
        for i in range(n_workers)
    ]
    t0 = time.time()
    for p in procs:
        p.start()
    # Failure gate: join FIRST (bounded), then drain (see minari_replay).
    for p in procs:
        p.join(timeout=600)
    wall = time.time() - t0
    results = []
    while True:
        try:
            results.append(q.get_nowait())
        except queue.Empty:
            break
    for p in procs:
        if p.is_alive():
            p.terminate()
            raise TimeoutError("replay worker hung (>600s)")
        if p.exitcode != 0:
            raise RuntimeError(f"replay worker exitcode={p.exitcode}")
    if len(results) != len(procs):
        raise RuntimeError(
            f"replay worker result shortfall: {len(results)}/{len(procs)}")
    total, wsum, peak_mb = 0, 0.0, 0.0
    for n, w, pm in results:
        total += n
        wsum += w
        peak_mb = max(peak_mb, pm)
    return {
        "transitions": total,
        "wall_secs": wall,
        "trans_per_sec": total / wall,
        "checksum": wsum,
        "peak_child_rss_mb": peak_mb,
    }
