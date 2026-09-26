"""Minari candidate: umaze-v2 loads lazily with recorded size + hash.

Skipped when the dataset is not downloaded (selection record, not code).
"""

import hashlib
from pathlib import Path

import pytest

minari = pytest.importorskip("minari")

DATASET_ID = "D4RL/antmaze/umaze-v2"
DATA_FILE = (
    Path.home() / ".minari" / "datasets" / "D4RL" / "antmaze" / "umaze-v2"
    / "data" / "main_data.hdf5"
)
EXPECTED_SHA256 = "68eadf8a02f42ec4eec0f3b5ee29317051feb36d93ce629fff702b34159ed669"

pytestmark = pytest.mark.skipif(
    not DATA_FILE.exists(), reason="umaze-v2 not downloaded")


def test_umaze_size_and_hash():
    h = hashlib.sha256()
    with open(DATA_FILE, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    assert h.hexdigest() == EXPECTED_SHA256
    ds = minari.load_dataset(DATASET_ID)
    assert ds.total_steps == 1_000_000
    assert ds.total_episodes == 3834


def test_umaze_lazy_episode_iterate():
    ds = minari.load_dataset(DATASET_ID)
    seen = 0
    for ep in ds.iterate_episodes(episode_indices=[0, 1]):
        assert ep.actions.shape[1] == 8
        seen += 1
    assert seen == 2
