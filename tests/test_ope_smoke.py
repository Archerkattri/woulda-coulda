"""Zoo DR smoke: estimates land on bandit truth, ESS healthy."""

import math

from woulda_coulda.ope_smoke import TRUTH, run_bandit_ope


def test_bandit_dr_on_truth():
    out = run_bandit_ope()
    for name in ("dm", "pdis", "dr", "sndr"):
        assert math.isfinite(out[name]), (name, out)
    assert abs(out["dr"] - TRUTH) <= 0.06, out
    assert abs(out["sndr"] - TRUTH) <= 0.06, out
    assert abs(out["dm"] - TRUTH) <= 0.06, out
    assert out["ess"] > 1_000, out
