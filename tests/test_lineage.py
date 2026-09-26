"""Lineage store: schema, idempotent reruns, metric/dataset round-trips."""

import sqlite3

from woulda_coulda.lineage import (
    LICENSE_DEFAULT,
    checkpoint,
    config_hash,
    connect,
    init_db,
    record_dataset,
    record_metric,
    record_run,
)

CFG = {"lr": 0.01, "depth": 3}


def test_config_hash_stable_and_order_insensitive():
    assert config_hash(CFG) == config_hash({"depth": 3, "lr": 0.01})
    assert len(config_hash(CFG)) == 64


def test_record_run_idempotent(tmp_path):
    con = connect(tmp_path / "lin.db")
    init_db(con)
    kw = dict(config=CFG, seed=7, data_hash="d" * 64, dataset_id="synthetic", split="dev")
    r1 = record_run(con, **kw)
    r2 = record_run(con, **kw)
    assert r1 == r2
    n = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    assert n == 1
    row = con.execute("SELECT license, status FROM runs WHERE run_id=?", (r1,)).fetchone()
    assert row == (LICENSE_DEFAULT, "ok")


def test_metric_roundtrip_and_replace(tmp_path):
    con = connect(tmp_path / "lin.db")
    init_db(con)
    r = record_run(con, config=CFG, seed=1, data_hash="e" * 64,
                   dataset_id="synthetic", split="select")
    record_metric(con, r, "ope.dr", 1.5)
    record_metric(con, r, "ope.dr", 2.5)
    val = con.execute(
        "SELECT value FROM metrics WHERE run_id=? AND name='ope.dr'", (r,)).fetchone()[0]
    assert val == 2.5


def test_dataset_record_and_wal(tmp_path):
    con = connect(tmp_path / "lin.db")
    init_db(con)
    mode = con.execute("PRAGMA journal_mode;").fetchone()[0]
    assert mode.lower() == "wal"
    record_dataset(con, dataset_id="D4RL/antmaze/umaze-v2", sha256="f" * 64,
                   episodes=3834, steps=1_000_000, minari_version="0.5.3")
    row = con.execute(
        "SELECT sha256, episodes, steps, license FROM datasets").fetchone()
    assert row == ("f" * 64, 3834, 1_000_000, LICENSE_DEFAULT)
    checkpoint(con)
    con.close()
