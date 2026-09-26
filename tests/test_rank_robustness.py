"""Rank-robustness re-analysis: synthetic-lineage unit checks (fast) +
one real end-to-end uniform-policy validity check (minari-backed)."""

import math

from woulda_coulda.lineage import connect, init_db, record_metric, record_run
from woulda_coulda.minari_ope import DATASET_ID, policy_values, split_reward_means
from woulda_coulda.rank_robustness import (
    estimator_ranks,
    load_ope_grid,
    uniform_check,
)

SPLITS = ("dev", "select", "final")


def _seed_grid(con, vals):
    """vals: {(split, policy): {est: v}} -> lineage rows."""
    for (split, policy), ests in vals.items():
        for est, v in ests.items():
            run_id = record_run(
                con, config={"policy": policy, "estimator": est}, seed=0,
                data_hash="test", dataset_id=DATASET_ID, split=split)
            record_metric(con, run_id, "ope_value", v)


def test_estimator_ranks_known_order(tmp_path):
    con = connect(tmp_path / "lin.db")
    init_db(con)
    # Estimator A replicates ranks; estimator B flips on select.
    vals = {}
    for s in SPLITS:
        vals[(s, "p1")] = {"A": 0.1, "B": 0.1 if s != "select" else 0.3}
        vals[(s, "p2")] = {"A": 0.2, "B": 0.2 if s != "select" else 0.05}
        vals[(s, "p3")] = {"A": 0.3, "B": 0.3}
    _seed_grid(con, vals)
    out = estimator_ranks(load_ope_grid(con, DATASET_ID))
    assert out["A"]["spearman"] == {
        "dev_select": 1.0, "select_final": 1.0, "dev_final": 1.0}
    assert out["B"]["spearman"]["dev_select"] < 1.0


def test_uniform_check_math(tmp_path):
    con = connect(tmp_path / "lin.db")
    init_db(con)
    vals = {(s, "uniform"): {"e": 0.02} for s in SPLITS}
    _seed_grid(con, vals)
    out = uniform_check(
        load_ope_grid(con, DATASET_ID),
        {"dev": 0.02, "select": 0.02, "final": 0.02})
    assert out["e"]["std_across_splits"] == 0.0
    assert out["e"]["max_abs_dev_from_split_mean"] == 0.0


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
