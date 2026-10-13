"""Minari-fed full lazy replay check (slow)."""

import pytest

from woulda_coulda.minari_replay import run_minari_replay


@pytest.mark.slow
def test_umaze_full_sharded_pass():
    out = run_minari_replay("D4RL/antmaze/umaze-v2", n_workers=4)
    assert out["episodes"] == out["expected_episodes"] == 3834
    assert out["transitions"] == out["expected_steps"] == 1_000_000
    assert out["reward_sum"] != 0.0
