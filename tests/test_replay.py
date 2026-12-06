"""Replay harness: small-N correctness + throughput regression floor.

The floor is a *harness* guard, not a hardware benchmark. A busy machine can
lose an order of magnitude in absolute throughput while the harness itself is
unchanged, so the test scores two things on the same run:

* parallel scaling, 8 workers against 1 worker on this machine. This is the
  regression signal that does not depend on absolute machine speed: a real
  harness regression (pickling, spawn cost, queue contention) collapses the
  ratio towards 1.0 on any hardware. The bar is 2x, not linear speedup,
  because a 2-performance-core laptop or a shared machine cannot deliver more
  and the harness was never the bottleneck there.
* the absolute floor of 200,000 transitions/s, kept because it is the
  published number, but measured as the best of several attempts so transient
  load does not decide the verdict.

The floor test is marked slow (multi-second, machine-sensitive) and is opt-in:
the default suite runs with `-m 'not slow'`, and `pytest -m slow` re-enables it.
It skips rather than fails on machines with fewer than four logical CPUs, where
an 8-worker ratio cannot mean anything.
"""

import math
import os

import pytest

from woulda_coulda.replay import run_replay

PER_WORKER = 200_000
WORKERS = 8
TOTAL = PER_WORKER * WORKERS
FLOOR = 200_000
MIN_SCALING = 2.0  # 8 workers must at least double 1-worker throughput
MIN_CPUS = 4
MAX_ATTEMPTS = 3


def test_small_replay_correctness():
    out = run_replay(n_workers=2, transitions_per_worker=5_000, obs_dim=8, seed=0)
    assert out["transitions"] == 10_000
    assert math.isfinite(out["checksum"]) and out["checksum"] > 0
    assert out["trans_per_sec"] > 0
    assert out["peak_child_rss_mb"] > 0


def _measure(seed):
    """One paired measurement: 1-worker reference and the 8-worker run."""
    single = run_replay(
        n_workers=1, transitions_per_worker=PER_WORKER, obs_dim=64, seed=seed)
    multi = run_replay(
        n_workers=WORKERS, transitions_per_worker=PER_WORKER, obs_dim=64,
        seed=seed)
    return single, multi


@pytest.mark.slow
def test_throughput_regression_floor():
    cpus = os.cpu_count() or 1
    if cpus < MIN_CPUS:
        pytest.skip(f"needs >= {MIN_CPUS} logical CPUs to score scaling, found {cpus}")

    attempts = [_measure(seed) for seed in range(MAX_ATTEMPTS)]
    single, best = max(attempts, key=lambda pair: pair[1]["trans_per_sec"])

    assert best["transitions"] == TOTAL, best

    scaling = best["trans_per_sec"] / single["trans_per_sec"]
    assert scaling >= MIN_SCALING, {
        "single": single["trans_per_sec"],
        "multi": best["trans_per_sec"],
        "scaling": scaling,
    }
    assert best["peak_child_rss_mb"] < 256, best
    assert best["trans_per_sec"] >= FLOOR, {
        "measured": best["trans_per_sec"],
        "floor": FLOOR,
        "note": "best of %d attempts; a busy machine can still miss this"
                % MAX_ATTEMPTS,
    }
