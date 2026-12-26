import sqlite3

import pytest

from woulda_coulda import lineage


@pytest.fixture
def db():
    con = lineage.connect(":memory:")
    try:
        lineage.init_db(con)
        yield con
    finally:
        con.close()


def record(db, seed):
    return lineage.record_run(
        db, config={}, seed=seed, data_hash="hash", dataset_id="data", split="dev"
    )


def test_lookup_only_on_conflict_with_stale_lastrowid(db):
    statements = []
    db.set_trace_callback(statements.append)
    first = record(db, 1)
    second = record(db, 2)
    assert first != second
    assert not any(sql.startswith("SELECT") for sql in statements)
    assert db.execute("SELECT last_insert_rowid()").fetchone()[0] != first
    assert record(db, 1) == first
    assert sum(sql.startswith("SELECT run_id FROM runs") for sql in statements) == 1
    assert len(lineage.attempts_for(db, first)) == 2
    assert len(lineage.attempts_for(db, second)) == 1


def test_trigger_insert_does_not_supply_run_id(db):
    db.executescript("""
        CREATE TABLE audit (id INTEGER PRIMARY KEY);
        CREATE TRIGGER audit_run AFTER INSERT ON runs BEGIN
            INSERT INTO audit VALUES (99);
        END;
    """)
    run_id = record(db, 1)
    assert db.execute("SELECT id FROM audit").fetchone() == (99,)
    assert db.execute("SELECT run_id FROM runs").fetchone() == (run_id,)


def test_trigger_ignore_and_abort_preserve_errors(db):
    record(db, 1)
    db.executescript("""
        CREATE TRIGGER reject_run BEFORE INSERT ON runs BEGIN
            SELECT RAISE(IGNORE) WHERE NEW.seed = 2;
            SELECT RAISE(ABORT, 'rejected') WHERE NEW.seed = 3;
        END;
    """)
    with pytest.raises(AssertionError):
        record(db, 2)
    with pytest.raises(sqlite3.IntegrityError, match="rejected"):
        record(db, 3)
    assert db.execute("SELECT count(*) FROM run_attempts").fetchone() == (1,)
