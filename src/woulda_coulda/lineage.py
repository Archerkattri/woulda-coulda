"""SQLite run-lineage store (V4 P2 final + exec-support §d).

One connection per process, single-writer pattern (workers compute, parent
writes). DB lives on the Linux FS (DrvFs stalls); default path below.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

LICENSE_DEFAULT = "CC-BY-4.0 + cite fu2020d4rl (+ attribution text)"

DEFAULT_DB = Path.home() / ".feasibility" / "woulda-coulda" / "lineage.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id       INTEGER PRIMARY KEY,
  config_hash  TEXT NOT NULL,
  config_json  TEXT NOT NULL,
  seed         INTEGER NOT NULL,
  data_hash    TEXT NOT NULL,
  dataset_id   TEXT NOT NULL,
  split        TEXT NOT NULL,
  optuna_version TEXT,
  study_name   TEXT,
  trial_number INTEGER,
  pruner_json  TEXT,
  license      TEXT NOT NULL DEFAULT 'CC-BY-4.0 + cite fu2020d4rl (+ attribution text)',
  started_utc  TEXT NOT NULL,
  ended_utc    TEXT,
  status       TEXT NOT NULL,
  UNIQUE (config_hash, seed, data_hash, split)
);
CREATE TABLE IF NOT EXISTS metrics (
  run_id   INTEGER NOT NULL REFERENCES runs(run_id),
  name     TEXT NOT NULL,
  value    REAL NOT NULL,
  PRIMARY KEY (run_id, name)
);
CREATE TABLE IF NOT EXISTS datasets (
  dataset_id     TEXT PRIMARY KEY,
  sha256         TEXT NOT NULL,
  episodes       INTEGER NOT NULL,
  steps          INTEGER NOT NULL,
  minari_version TEXT NOT NULL,
  license        TEXT NOT NULL DEFAULT 'CC-BY-4.0 + cite fu2020d4rl (+ attribution text)',
  recorded_utc   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_data ON runs(dataset_id, split);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=30.0)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA busy_timeout=5000;")
    con.execute("PRAGMA synchronous=NORMAL;")
    con.execute("PRAGMA foreign_keys=ON;")
    return con


def init_db(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA)
    con.commit()


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def record_run(
    con: sqlite3.Connection,
    *,
    config: dict,
    seed: int,
    data_hash: str,
    dataset_id: str,
    split: str,
    status: str = "ok",
    optuna_version: str | None = None,
    study_name: str | None = None,
    trial_number: int | None = None,
    pruner_json: str | None = None,
    license: str = LICENSE_DEFAULT,  # noqa: A002 - column name
) -> int:
    chash = config_hash(config)
    con.execute(
        """INSERT OR IGNORE INTO runs
           (config_hash, config_json, seed, data_hash, dataset_id, split,
            optuna_version, study_name, trial_number, pruner_json, license,
            started_utc, status)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            chash,
            json.dumps(config, sort_keys=True),
            seed,
            data_hash,
            dataset_id,
            split,
            optuna_version,
            study_name,
            trial_number,
            pruner_json,
            license,
            utcnow(),
            status,
        ),
    )
    con.commit()
    row = con.execute(
        "SELECT run_id FROM runs WHERE config_hash=? AND seed=? AND data_hash=? AND split=?",
        (chash, seed, data_hash, split),
    ).fetchone()
    assert row is not None
    return int(row[0])


def record_metric(con: sqlite3.Connection, run_id: int, name: str, value: float) -> None:
    con.execute(
        "INSERT OR REPLACE INTO metrics (run_id, name, value) VALUES (?, ?, ?)",
        (run_id, name, float(value)),
    )
    con.commit()


def record_dataset(
    con: sqlite3.Connection,
    *,
    dataset_id: str,
    sha256: str,
    episodes: int,
    steps: int,
    minari_version: str,
    license: str = LICENSE_DEFAULT,  # noqa: A002 - column name
) -> None:
    con.execute(
        """INSERT OR REPLACE INTO datasets
           (dataset_id, sha256, episodes, steps, minari_version, license, recorded_utc)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (dataset_id, sha256, episodes, steps, minari_version, license, utcnow()),
    )
    con.commit()


def checkpoint(con: sqlite3.Connection) -> None:
    con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
