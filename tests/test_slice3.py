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
from woulda_coulda.prospective import dev_select_final, systems_rank_corr
from woulda_coulda.real_eval_study import (
    STUDY_NAME,
    WORKER_CHOICES,
    rung_episodes,
    run_real_study,
    split_digest,
)


def test_subset_replay_correctness():
    out = run_minari_replay(DATASET_ID, n_workers=2, episode_indices=list(range(20)))
    assert out["episodes"] == 20
    assert out["expected_episodes"] == 3834
    assert out["transitions"] > 0
    assert out["wall_secs"] > 0 and out["trans_per_sec"] > 0
    assert out["reward_sum"] != 0.0


def test_real_study_tiny_with_lineage(tmp_path):
    con = connect(tmp_path / "lin.db")
    init_db(con)
    out = run_real_study(n_trials=3, lineage_con=con)
    assert out["study_name"] == STUDY_NAME
    assert out["optuna_version"] == optuna.__version__
    assert out["best_value"] is not None and out["best_value"] > 0
    assert out["best_params"]["n_workers"] in WORKER_CHOICES
    assert out["n_trials_recorded"] == 3
    assert out["n_complete"] + out["n_pruned"] == 3
    n_runs = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    assert n_runs == 3
    row = con.execute(
        "SELECT split, dataset_id, pruner_json FROM runs LIMIT 1").fetchone()
    assert row[0] == "dev" and row[1] == DATASET_ID
    assert "HyperbandPruner" in row[2]
    cfg = con.execute("SELECT config_json FROM runs LIMIT 1").fetchone()[0]
    assert split_digest() in cfg


def test_rung_episodes_use_the_seeded_dev_split():
    n = 3834
    splits = dev_select_final(n)
    assert len(splits["dev"]) == n // 3
    for rung in (1, 3, 9, 27):
        eps = rung_episodes(rung)
        assert len(eps) == 10 * rung
        assert eps == splits["dev"][: 10 * rung]
        assert set(eps).isdisjoint(splits["select"])
        assert set(eps).isdisjoint(splits["final"])
    # Rungs must be nested so a larger rung contains the smaller one.
    assert set(rung_episodes(1)) <= set(rung_episodes(3))


def test_systems_rank_corr_tiny_mechanics(tmp_path):
    con = connect(tmp_path / "lin.db")
    init_db(con)
    tiny = {s: list(range(i * 20, i * 20 + 20)) for i, s in enumerate(("dev", "select", "final"))}
    out = systems_rank_corr(n_workers_choices=(1, 2), lineage_con=con, splits=tiny)
    assert set(out["spearman"]) == {"dev_select", "select_final", "dev_final"}
    for v in out["spearman"].values():
        assert math.isnan(v) or -1.0 <= v <= 1.0
    assert "rank_diagnostics" in out
    n_runs = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    assert n_runs == 2 * 3  # configs x splits
