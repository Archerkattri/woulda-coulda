"""The W2 split-sensitivity artifact must agree with its own inputs.

`reports/fourrooms-ope-repetitions.json` stores every split's per-policy
numbers and an aggregate table. The aggregate is derived, so a reader must be
able to recompute it from the per-split rows; the markdown must be exactly what
the renderer produces from the JSON; and the canonical seed must still
reproduce the committed single-split report. These tests pin those three
properties without re-running any estimator.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import w2_ope_repetitions as w2rep  # noqa: E402

JSON_PATH = ROOT / "reports" / "fourrooms-ope-repetitions.json"
MD_PATH = ROOT / "reports" / "fourrooms-ope-repetitions.md"


@pytest.fixture(scope="module")
def summary():
    if not JSON_PATH.exists():
        pytest.skip("no repetition artifact present")
    return json.loads(JSON_PATH.read_text(encoding="utf-8"))


def test_every_split_covers_the_whole_bank(summary):
    names = list(w2rep.BANK_NAMES)
    assert len(summary["splits"]) == len(summary["seeds"])
    for split in summary["splits"]:
        assert [r["policy"] for r in split["rows"]] == names
        for row in split["rows"]:
            for key in ("ess", "pdis", "dr", "dm", "sndr", "oracle"):
                assert math.isfinite(row[key]), (split["seed"], key)


def test_uniform_ess_equals_the_final_split_size(summary):
    for split in summary["splits"]:
        uniform = next(r for r in split["rows"] if r["policy"] == "uniform")
        # Uniform evaluation has weight 1 on every trajectory, so its ESS is
        # exactly the number of episodes in the split.
        assert uniform["ess"] == pytest.approx(split["final_episodes"], rel=1e-9)


def test_plumbing_check_holds_in_every_split(summary):
    for split in summary["splits"]:
        assert split["plumbing_abs_error"] < 1e-9, split["seed"]


def test_aggregate_reproduces_from_the_per_split_rows(summary):
    names = list(w2rep.BANK_NAMES)
    for est in summary["estimators"]:
        for name in names:
            values = np.array([
                s["rows"][names.index(name)][est] for s in summary["splits"]
            ])
            got = summary["aggregate"]["values"][est][name]
            assert got["mean"] == pytest.approx(values.mean(), rel=1e-9)
            assert got["sd"] == pytest.approx(values.std(ddof=1), rel=1e-9)
            assert got["min"] == pytest.approx(values.min(), rel=1e-9)
            assert got["max"] == pytest.approx(values.max(), rel=1e-9)


def test_canonical_seed_reproduces_the_committed_report(summary):
    canonical = json.loads(
        (ROOT / "reports" / "fourrooms-policy-bank.json").read_text(encoding="utf-8"))
    splits = [s for s in summary["splits"] if s["seed"] == w2rep.CANONICAL_SEED]
    assert len(splits) == 1
    split = splits[0]
    assert split["split_sha256"] == canonical["split_sha256"]
    assert split["canonical_split_match"] is True
    assert split["canonical_discrepancy"] < w2rep.RANK_TOL


def test_markdown_is_exactly_the_renderer_output(summary):
    assert MD_PATH.read_text(encoding="utf-8") == w2rep.render(summary)
