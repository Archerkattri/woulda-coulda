"""SQLite run-lineage store (V4 P2 final + exec-support §d).

One connection per process, single-writer pattern (workers compute, parent
writes). DB lives on the Linux FS (DrvFs stalls); default path below.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from functools import lru_cache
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
CREATE TABLE IF NOT EXISTS run_attempts (
  attempt_id  INTEGER PRIMARY KEY,
  run_id      INTEGER NOT NULL REFERENCES runs(run_id),
  started_utc TEXT NOT NULL,
  ended_utc   TEXT,
  status      TEXT NOT NULL,
  detail      TEXT
);
CREATE INDEX IF NOT EXISTS idx_attempts_run ON run_attempts(run_id);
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


@lru_cache(maxsize=1)
def run_provenance() -> dict:
    """Return source and runtime identity for this process's lineage rows."""
    module_file = Path(__file__).resolve()
    candidate_root = module_file.parents[2]
    in_checkout = (
        (candidate_root / "src" / "woulda_coulda" / "lineage.py").resolve()
        == module_file
    )
    root = candidate_root if in_checkout else None
    digest = hashlib.sha256()
    if root is not None:
        source_files = [
            path
            for directory in (root / "src", root / "scripts")
            if directory.exists()
            for path in directory.rglob("*.py")
            if "__pycache__" not in path.parts
        ]
    else:
        source_files = [
            path for path in module_file.parent.rglob("*.py")
            if "__pycache__" not in path.parts
        ]
    for path in sorted(source_files):
        relative = (
            path.relative_to(root).as_posix() if root is not None
            else f"package/{path.relative_to(module_file.parent).as_posix()}"
        ).encode("utf-8")
        digest.update(relative + b"\0" + path.read_bytes() + b"\0")
    if root is not None:
        for name in ("pyproject.toml", "requirements.txt", "requirements.lock"):
            path = root / name
            if path.is_file():
                digest.update(name.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")

    try:
        if root is None:
            raise FileNotFoundError("installed package has no checkout metadata")
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            [
                "git", "status", "--porcelain=v1", "--untracked-files=all", "--",
                "src", "scripts", "pyproject.toml", "requirements.txt",
                "requirements.lock",
            ],
            cwd=root, text=True, stderr=subprocess.DEVNULL,
        )
        dirty_source = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        revision = None
        dirty_source = None if root is None else True

    packages = {}
    for distribution in (
        "woulda-coulda", "minari", "scope-rl", "optuna", "numpy", "scikit-learn"
    ):
        try:
            packages[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            packages[distribution] = None

    return {
        "source_revision": revision,
        "source_sha256": digest.hexdigest(),
        "source_dirty": dirty_source,
        "python": sys.version.split()[0],
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "packages": packages,
    }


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
    if "_run_provenance" in config:
        raise ValueError("config key '_run_provenance' is reserved by lineage")
    run_config = {**config, "_run_provenance": run_provenance()}
    chash = config_hash(run_config)
    cursor = con.execute(
        """INSERT OR IGNORE INTO runs
           (config_hash, config_json, seed, data_hash, dataset_id, split,
            optuna_version, study_name, trial_number, pruner_json, license,
            started_utc, status)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            chash,
            json.dumps(run_config, sort_keys=True),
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
    # An ignored insert can retain a previous insert's lastrowid.
    if cursor.rowcount == 1 and cursor.lastrowid is not None:
        run_id = cursor.lastrowid
    else:
        row = con.execute(
            "SELECT run_id FROM runs WHERE config_hash=? AND seed=? AND data_hash=? AND split=?",
            (chash, seed, data_hash, split),
        ).fetchone()
        assert row is not None
        run_id = int(row[0])
    # The run row is the immutable experiment identity; this row records the
    # attempt that just started. A rerun of the same identity therefore keeps
    # earlier attempt evidence instead of overwriting it.
    con.execute(
        """INSERT INTO run_attempts (run_id, started_utc, status)
           VALUES (?, ?, ?)""",
        (run_id, utcnow(), "running"),
    )
    con.commit()
    return run_id


def finish_run(
    con: sqlite3.Connection,
    run_id: int,
    *,
    status: str = "ok",
    detail: str | None = None,
) -> None:
    """Close a run and every attempt still open for it.

    ``started_utc`` was always populated but ``ended_utc`` never was, so
    failure/timeout provenance could not be reconstructed. This is the
    single place that stamps completion.
    """
    now = utcnow()
    con.execute(
        "UPDATE runs SET ended_utc = ?, status = ? WHERE run_id = ?",
        (now, status, run_id),
    )
    con.execute(
        """UPDATE run_attempts SET ended_utc = ?, status = ?,
           detail = COALESCE(?, detail)
           WHERE run_id = ? AND ended_utc IS NULL""",
        (now, status, detail, run_id),
    )
    con.commit()


def attempts_for(con: sqlite3.Connection, run_id: int) -> list[dict]:
    rows = con.execute(
        """SELECT attempt_id, started_utc, ended_utc, status, detail
           FROM run_attempts WHERE run_id = ? ORDER BY attempt_id""",
        (run_id,),
    ).fetchall()
    return [
        {
            "attempt_id": r[0],
            "started_utc": r[1],
            "ended_utc": r[2],
            "status": r[3],
            "detail": r[4],
        }
        for r in rows
    ]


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
