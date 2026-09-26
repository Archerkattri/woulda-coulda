"""Minari-fed replay: shard math (fast) + full lazy pass (slow)."""

import pytest

from woulda_coulda.minari_replay import run_minari_replay, shard_indices


def test_shard_indices_partition():
    for n in (0, 1, 7, 100):
        parts = [shard_indices(n, 4, s) for s in range(4)]
        assert sorted(i for p in parts for i in p) == list(range(n))
        sizes = sorted(len(p) for p in parts)
        assert sizes[-1] - sizes[0] <= 1


@pytest.mark.slow
def test_umaze_full_sharded_pass():
    out = run_minari_replay("D4RL/antmaze/umaze-v2", n_workers=4)
    assert out["episodes"] == out["expected_episodes"] == 3834
    assert out["transitions"] == out["expected_steps"] == 1_000_000
    assert out["reward_sum"] != 0.0
