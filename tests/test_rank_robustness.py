"""Real Minari-backed uniform-policy validity check."""

import math

from woulda_coulda.minari_ope import DATASET_ID, policy_values, split_reward_means

SPLITS = ("dev", "select", "final")


def test_uniform_pdis_equals_split_mean_real_data():
    """End-to-end validity: uniform-eval weights are exactly 1, so the
    uniform-policy PDIS value must equal the empirical split mean to
    float precision (validates padding/pscore/eval-dist end to end).

    Blocks verified to contain successes (non-vacuity guarded); SNDR/DR
    deviate via Q-hat control variates (expected finite-sample terms),
    so they get a loose sanity bound only, not exactness.
    """
    splits = {s: list(range(a, a + 100))
              for s, a in zip(SPLITS, (100, 200, 300))}
    means = split_reward_means(splits)
    assert all(m > 0 for m in means.values()), means  # non-vacuity
    for s, idx in splits.items():
        pv = policy_values(idx)["uniform"]
        assert math.isclose(pv["pdis"], means[s], abs_tol=1e-9), (s, pv, means)
        assert math.isfinite(pv["sndr"]) and abs(pv["sndr"] - means[s]) < 0.05
