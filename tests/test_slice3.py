"""Slice 3: real-eval study + prospective gates (small-N mechanics).

Full runs live in scripts/ (run_slice3_study.py, run_prospective_gates.py);
these tests pin mechanics, determinism, and lineage on tiny budgets.
Correlation THRESHOLDS are never asserted (V4 kill discipline: gates
measure; claims follow measurements).
"""

import math
import optuna

from woulda_coulda.lineage import connect, init_db
from woulda_coulda.minari_replay import DATASET_ID, run_minari_replay
from woulda_coulda.prospective import (
    dev_select_final,
    estimator_rank_corr,
    risk_return_table,
    spearman,
    systems_rank_corr,
)
from woulda_coulda.real_eval_study import (
    STUDY_NAME,
    WORKER_CHOICES,
    rung_episodes,
    run_real_study,
)


def test_subset_replay_correctness():
    out = run_minari_replay(DATASET_ID, n_workers=2, episode_indices=list(range(20)))
    assert out["episodes"] == 20
    assert out["expected_episodes"] == 3834
    assert out["transitions"] > 0
    assert out["wall_secs"] > 0 and out["trans_per_sec"] > 0
    assert out["reward_sum"] != 0.0


def test_study_rungs_inside_dev_third():
    dev = set(dev_select_final(3834)["dev"])
    assert set(rung_episodes(27)) <= dev  # tuning never sees select/final


def test_real_study_tiny_with_lineage(tmp_path):
    con = connect(tmp_path / "lin.db")
    init_db(con)
    out = run_real_study(n_trials=3, lineage_con=con)
    assert out["study_name"] == STUDY_NAME
    assert out["optuna_version"] == optuna.__version__
    assert out["best_value"] is not None and out["best_value"] > 0
    assert out["best_params"]["n_workers"] in WORKER_CHOICES
    n_runs = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    assert n_runs == 3
    row = con.execute(
        "SELECT split, dataset_id, pruner_json FROM runs LIMIT 1").fetchone()
    assert row[0] == "dev" and row[1] == DATASET_ID
    assert "HyperbandPruner" in row[2]


def test_spearman_known_values():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2, 3, 4], [40, 30, 20, 10]) == -1.0
    r = spearman([1, 2, 3], [2, 1, 3])
    assert -1.0 <= r <= 1.0


def test_systems_rank_corr_tiny_mechanics(tmp_path):
    con = connect(tmp_path / "lin.db")
    init_db(con)
    tiny = {s: list(range(i * 20, i * 20 + 20)) for i, s in enumerate(("dev", "select", "final"))}
    out = systems_rank_corr(n_workers_choices=(1, 2), lineage_con=con, splits=tiny)
    assert set(out["spearman"]) == {"dev_select", "select_final", "dev_final"}
    for v in out["spearman"].values():
        assert -1.0 <= v <= 1.0
    n_runs = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    assert n_runs == 2 * 3  # configs x splits


def test_estimator_rank_corr_deterministic():
    a = estimator_rank_corr(n=5000, seeds=(0, 1, 2))
    b = estimator_rank_corr(n=5000, seeds=(0, 1, 2))
    assert a == b
    for vals in a["values"].values():
        assert all(math.isfinite(v) for v in vals)


def test_risk_return_finite():
    rows = risk_return_table(n=5000, seeds=range(3))
    assert set(rows) == {"dm", "pdis", "dr", "sndr"}
    for e, r in rows.items():
        assert math.isfinite(r["mean"]) and r["std"] >= 0, e
        assert abs(r["mean"] - r["truth"]) < 0.2, (e, r)
