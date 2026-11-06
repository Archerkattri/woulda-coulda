"""Multiprocessing CPU replay harness, slice 1 (synthetic transitions).

Workers compute shards and return aggregates through a Queue; only the
parent writes to SQLite (single-writer pattern). Minari-fed replay builds
on this worker topology in slice 2.
"""
from __future__ import annotations

import ctypes
import multiprocessing as mp
import queue
import sys
import time
from ctypes import wintypes

import numpy as np


def _peak_rss_mb() -> float:
    """Peak resident set of this process in MiB, or 0.0 if unavailable.

    VmHWM from /proc is the only per-process truthful peak: ru_maxrss is
    inherited across fork (spawn included: fork+exec preserves the
    parent's watermark), and RUSAGE_CHILDREN is a process-lifetime max
    over every child's lineage. Both over-report after heavy parents.

    Windows has no ``resource`` module, so peak working set is read via
    ``GetProcessMemoryInfo`` instead; the harness must import and run
    there too (see W1 platform support in the release plan).
    """
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass

    if sys.platform == "win32":
        return _peak_working_set_mb()

    try:
        import resource
    except ImportError:  # pragma: no cover - non-Unix, non-Windows
        return 0.0
    # Linux reports KiB, macOS reports bytes.
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _peak_working_set_mb() -> float:
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
    get_info = ctypes.windll.psapi.GetProcessMemoryInfo  # type: ignore[attr-defined]
    # Explicit types matter on 64-bit: the default int conversion truncates
    # the HANDLE and the call fails with ERROR_INVALID_HANDLE.
    get_info.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    get_info.restype = wintypes.BOOL
    ok = get_info(
        ctypes.windll.kernel32.GetCurrentProcess(),  # type: ignore[attr-defined]
        ctypes.byref(counters),
        counters.cb,
    )
    if not ok:
        return 0.0
    return counters.PeakWorkingSetSize / (1024 * 1024)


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
    timeout_secs: float = 600.0,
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
    deadline = t0 + timeout_secs
    for p in procs:
        p.start()
    # Failure gate: join FIRST (bounded by one global deadline), then drain.
    for p in procs:
        p.join(timeout=max(0.0, deadline - time.time()))
    wall = time.time() - t0
    results = []
    while True:
        try:
            results.append(q.get_nowait())
        except queue.Empty:
            break
    if any(p.is_alive() for p in procs):
        # Reap every child, not just the one observed hung: a partial
        # teardown leaks processes into the next trial.
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=30)
        raise TimeoutError(f"replay worker hung (>{timeout_secs:g}s global deadline)")
    for p in procs:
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
