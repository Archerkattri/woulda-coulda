"""Failure gates: worker crashes surface as errors, never hangs.

Crash injection relies on fork inheriting the monkeypatched target
(minari path uses fork; synthetic replay path uses spawn and is not
injected here — its join-before-drain shape is covered by review).
"""

import pytest

import woulda_coulda.minari_replay as mr
from woulda_coulda.minari_replay import CONTEXT, DATASET_ID


def _boom(*args, **kwargs):
    raise RuntimeError("injected worker crash")


@pytest.mark.skipif(
    CONTEXT != "fork",
    reason="crash injection relies on fork inheriting the patched target",
)
def test_minari_worker_crash_raises_not_hangs(monkeypatch):
    monkeypatch.setattr(mr, "_worker", _boom)
    with pytest.raises(RuntimeError, match="exitcode"):
        mr.run_minari_replay(DATASET_ID, n_workers=2, episode_indices=[0, 1])
