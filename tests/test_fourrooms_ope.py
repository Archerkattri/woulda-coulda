"""Fourrooms OPE: dataset hash + uniform-behavior verification + rank
protocol mechanics on tiny slices. Full thirds run lives in
scripts/run_fourrooms_gates.py. No correlation thresholds asserted."""

import hashlib
import math
from pathlib import Path

import numpy as np

from woulda_coulda.lineage import connect, init_db
from woulda_coulda.minari_ope import (
    DATASET_ID,
    DATASET_SHA256,
    N_ACTIONS,
    POLICIES,
    assemble_split,
    policy_rank_corr,
    policy_values,
)

DATA_FILE = (
    Path.home() / ".minari" / "datasets" / "D4RL" / "minigrid"
    / "fourrooms-random-v0" / "data" / "main_data.hdf5"
)


def test_fourrooms_hash_and_schema():
    h = hashlib.sha256()
    with open(DATA_FILE, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    assert h.hexdigest() == DATASET_SHA256
    import minari

    ds = minari.load_dataset(DATASET_ID)
    assert ds.total_episodes == 10174
    assert ds.total_steps == 1000070


def test_behavior_uniform_from_data():
    import minari

    ds = minari.load_dataset(DATASET_ID)
    counts = np.zeros(N_ACTIONS, dtype=np.int64)
    for ep in ds.iterate_episodes():
        counts += np.bincount(np.asarray(ep.actions).reshape(-1),
                              minlength=N_ACTIONS)
    fracs = counts / counts.sum()
    assert np.all(np.abs(fracs - 1.0 / N_ACTIONS) < 0.01), fracs


def test_assemble_shapes_and_lengths():
    asm = assemble_split(list(range(12)))
    assert asm["n_traj"] == 12
    assert len(asm["action"]) == 12 * 100
    assert len(asm["lengths"]) == 12
    assert asm["state"].shape[0] == 12 * 100


def test_policy_values_tiny_deterministic():
    idx = list(range(30))
    a, b = policy_values(idx), policy_values(idx)
    assert a == b
    assert set(a) == set(POLICIES)
    for p, ests in a.items():
        assert set(ests) == {"dm", "pdis", "dr", "sndr"}, p
        assert all(math.isfinite(v) for v in ests.values()), (p, ests)


def test_policy_rank_corr_tiny_with_lineage(tmp_path):
    con = connect(tmp_path / "lin.db")
    init_db(con)
    splits = {s: list(range(i * 30, i * 30 + 30))
              for i, s in enumerate(("dev", "select", "final"))}
    out = policy_rank_corr(splits, lineage_con=con)
    assert set(out["spearman"]) == {"dev_select", "select_final", "dev_final"}
    for v in out["spearman"].values():
        assert -1.0 <= v <= 1.0
    n_runs = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    assert n_runs == 4 * 4 * 3  # policies x estimators x splits
    row = con.execute(
        "SELECT dataset_id, split FROM runs LIMIT 1").fetchone()
    assert row[0] == DATASET_ID
