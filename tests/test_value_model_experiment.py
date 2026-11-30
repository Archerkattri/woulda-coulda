"""Preregistration guards for the W2 value-model experiment.

The experiment changes exactly one factor, the Q-hat feature map. These tests
pin that factor and the declared fold/seed constants, so the run cannot drift
from section 5k without a visible edit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import run_w2_value_model_experiment as exp  # noqa: E402

HORIZON = exp.HORIZON
N_ACTIONS = exp.N_ACTIONS


def test_declared_constants_are_pinned():
    assert exp.FOLDS == 2
    assert exp.QHAT_SEED_OFFSET == 17
    assert exp.ALPHA == 0.7
    assert exp.EPISODES == 5000
    assert exp.BASE_SEED == 21000000


def test_feature_map_adds_action_onehot_and_two_clock_columns():
    n = 6
    state = np.arange(n * 4, dtype=float).reshape(n, 4)
    action = np.array([0, 1, 2, 3, 4, 5])
    rows = np.array([0, 1, HORIZON - 1, HORIZON, HORIZON + 1, 2 * HORIZON])

    feats = exp._features(state, action, rows)

    assert feats.shape == (n, 4 + N_ACTIONS + 2)
    np.testing.assert_array_equal(feats[:, :4], state)
    np.testing.assert_array_equal(feats[:, 4:4 + N_ACTIONS],
                                  np.eye(N_ACTIONS)[action])
    t = feats[:, -2]
    np.testing.assert_allclose(t, (rows % HORIZON) / (HORIZON - 1))
    np.testing.assert_allclose(feats[:, -1], 1.0 - t)
    assert t.min() == 0.0 and t.max() == 1.0


def test_cross_fitted_qhat_is_shape_correct_and_zero_on_padding():
    n_traj = 4
    rows = n_traj * HORIZON
    rng = np.random.default_rng(0)
    asm = {
        "n_traj": n_traj,
        "state": rng.standard_normal((rows, 3)),
        "action": rng.integers(0, N_ACTIONS, rows),
        "reward": np.zeros(rows),
        "is_pad": np.zeros(rows, dtype=bool),
    }
    # Last trajectory is padded: mark its second half as padding.
    asm["is_pad"][-(HORIZON // 2):] = True

    qhat = exp.cross_fitted_qhat_time(asm, exp.FOLDS, 1)

    assert qhat.shape == (rows, N_ACTIONS)
    assert np.all(qhat[asm["is_pad"]] == 0.0)
    assert np.isfinite(qhat).all()


def test_committed_report_is_the_rendered_json():
    import json

    summary = json.loads(exp.REPORT_JSON.read_text(encoding="utf-8"))
    assert summary["status"] == "new experiment, not a gate re-run"
    assert summary["protocol"]["estimator_for_reading"] == "sndr"
    assert summary["dataset_sha256"] == (
        "e21b352fa0c1b7e6ca7d4cc39f07ab70f266561a8b43f85b19bdfa55d8d2b16c")
    assert exp.REPORT_MD.read_text(encoding="utf-8") == exp.render(summary) + "\n"


def test_report_does_not_reopen_the_gate():
    text = exp.REPORT_MD.read_text(encoding="utf-8")
    assert "new experiment, not a gate re-run" in text
    assert "gate verdict is unchanged" in text
    assert "passes_gate" not in text
