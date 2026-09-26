"""Replay harness: small-N correctness + throughput regression floor.

Floor test is marked slow (multi-second, machine-sensitive): it guards
against 10x collapses, not tight perf gates. V4 floor on an unloaded
machine is ~3e5 t/s at <100 MB child RSS.
"""

import math

import pytest

from woulda_coulda.replay import run_replay


def test_small_replay_correctness():
    out = run_replay(n_workers=2, transitions_per_worker=5_000, obs_dim=8, seed=0)
    assert out["transitions"] == 10_000
    assert math.isfinite(out["checksum"]) and out["checksum"] > 0
    assert out["trans_per_sec"] > 0
    assert out["peak_child_rss_mb"] > 0


@pytest.mark.slow
def test_throughput_regression_floor():
    # Max-of-3 filters machine-load noise (150k under full load vs 1M+ clean
    # on this box); guards against 10x collapses, not tight perf gates.
    outs = [
        run_replay(n_workers=8, transitions_per_worker=200_000, obs_dim=64, seed=i)
        for i in range(3)
    ]
    best = max(outs, key=lambda o: o["trans_per_sec"])
    assert best["transitions"] == 1_600_000
    assert best["trans_per_sec"] >= 200_000, best
    assert best["peak_child_rss_mb"] < 256, best
