"""Hyperband baseline runs end-to-end and records lineage (small-N)."""

import optuna

from woulda_coulda.hyperband_baseline import (
    STUDY_NAME,
    run_baseline,
)
from woulda_coulda.lineage import connect, init_db


def test_full_baseline_matches_recorded_result():
    out = run_baseline(n_trials=120)
    assert out["n_pruned"] == 100
    assert out["best_value"] == -0.02218029761476789
    assert out["best_params"] == {"lr": 0.001274598410389306, "depth": 5}


def test_baseline_end_to_end_with_lineage(tmp_path):
    con = connect(tmp_path / "lin.db")
    init_db(con)
    out = run_baseline(n_trials=12, lineage_con=con)
    assert out["study_name"] == STUDY_NAME
    assert out["optuna_version"] == optuna.__version__
    assert out["best_value"] is not None
    n_runs = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    assert n_runs == 12
    row = con.execute(
        "SELECT optuna_version, study_name, pruner_json FROM runs LIMIT 1").fetchone()
    assert row[0] == optuna.__version__ and row[1] == STUDY_NAME
    assert '"max_resource": 27' in row[2]
