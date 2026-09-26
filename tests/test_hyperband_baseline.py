"""Hyperband baseline runs end-to-end and records lineage (small-N)."""

import optuna

from woulda_coulda.hyperband_baseline import (
    STUDY_NAME,
    run_baseline,
    synthetic_eval,
)
from woulda_coulda.lineage import connect, init_db


def test_synthetic_eval_deterministic_optimum_shape():
    good = {"lr": 1e-3, "depth": 4}
    bad = {"lr": 1e-1, "depth": 1}
    assert synthetic_eval(good, 27, 0) > synthetic_eval(bad, 27, 0)
    assert synthetic_eval(good, 9, 5) == synthetic_eval(good, 9, 5)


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
