"""Failure gates: worker crashes surface as errors, never hangs.

The fork-only test injects a crash by monkeypatching the inherited target.
The spawn-path tests exercise the same join-drain gate through
`_collect_worker_results` with real child processes, so Windows and macOS
cover the failure path too.
"""

import multiprocessing as mp
import time

import pytest

import woulda_coulda.minari_replay as mr
from woulda_coulda.minari_replay import CONTEXT, DATASET_ID


def _boom(*args, **kwargs):
    raise RuntimeError("injected worker crash")


# Module-level targets: spawn pickles these by qualified name.
def _exit3_worker(q):
    raise SystemExit(3)


def _silent_worker(q):
    return None


def _slow_worker(q):
    time.sleep(60)


def _ok_worker(q):
    q.put((1, 10, 1.0))


def _collect(targets, timeout=30.0):
    ctx = mp.get_context(CONTEXT)
    q = ctx.Queue()
    procs = [ctx.Process(target=t, args=(q,)) for t in targets]
    t0 = time.time()
    for p in procs:
        p.start()
    try:
        return mr._collect_worker_results(
            procs, q, t0 + timeout, label="test worker")
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(timeout=10)


@pytest.mark.skipif(
    CONTEXT != "fork",
    reason="crash injection relies on fork inheriting the patched target",
)
def test_minari_worker_crash_raises_not_hangs(monkeypatch):
    monkeypatch.setattr(mr, "_worker", _boom)
    with pytest.raises(RuntimeError, match="exitcode"):
        mr.run_minari_replay(DATASET_ID, n_workers=2, episode_indices=[0, 1])


def test_collect_reports_nonzero_worker_exit():
    with pytest.raises(RuntimeError, match=r"test worker exitcode=3"):
        _collect([_exit3_worker])


def test_collect_reports_result_shortfall():
    with pytest.raises(RuntimeError, match=r"result shortfall: 0/1"):
        _collect([_silent_worker])


def test_collect_times_out_instead_of_hanging():
    t0 = time.time()
    with pytest.raises(TimeoutError, match=r"test worker hung"):
        _collect([_slow_worker], timeout=0.5)
    assert time.time() - t0 < 30


def test_collect_returns_worker_payloads():
    assert _collect([_ok_worker]) == [(1, 10, 1.0)]
