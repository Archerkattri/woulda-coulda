"""Protocol mechanics: seeded episode splits and honest rank reporting."""

import math

import numpy as np

from woulda_coulda.minari_ope import fit_qhat, fit_qhat_model, predict_qhat
from woulda_coulda.prospective import (
    dev_select_final,
    rank_diagnostics,
    spearman,
    split_rank_corr,
    splits_sha256,
    tie_fraction,
)


def test_seeded_split_is_deterministic_and_disjoint():
    a = dev_select_final(101, seed=7)
    b = dev_select_final(101, seed=7)
    assert a == b
    assert splits_sha256(a) == splits_sha256(b)

    seen: set[int] = set()
    for indices in a.values():
        assert indices == sorted(indices)
        assert not seen & set(indices)
        seen |= set(indices)
    assert seen == set(range(101))


def test_different_seed_changes_the_partition():
    a = dev_select_final(101, seed=7)
    b = dev_select_final(101, seed=8)
    assert a != b


def test_spearman_constant_vector_is_undefined():
    # A constant vector has no ordering; 1.0 would fake perfect replication.
    assert math.isnan(spearman([1.0, 1.0, 1.0], [0.0, 1.0, 2.0]))
    assert math.isnan(spearman([0.0, 1.0, 2.0], [5.0, 5.0, 5.0]))


def test_rank_diagnostics_names_the_undefined_pair():
    values = {"dev": [1.0, 1.0, 1.0], "select": [1.0, 2.0, 3.0],
              "final": [3.0, 2.0, 1.0]}
    diag = rank_diagnostics(values)
    assert "dev_select" in diag["undefined_pairs"]
    assert "dev_final" in diag["undefined_pairs"]
    assert diag["constant_splits"] == ["dev"]
    assert tie_fraction(values["dev"]) == 1.0
    assert tie_fraction(values["select"]) == 0.0


def test_qhat_can_be_fitted_on_separate_episodes():
    rng = np.random.default_rng(0)
    state = rng.standard_normal((200, 5))
    action = rng.integers(0, 7, 200)
    reward = rng.standard_normal(200)
    model = fit_qhat_model(state, action, reward)

    other = rng.standard_normal((100, 5))
    qhat = predict_qhat(model, other)
    assert qhat.shape == (100, 7)
    # In-slice fit is the same model evaluated on its own states.
    assert np.allclose(fit_qhat(state, action, reward), predict_qhat(model, state))


def test_split_rank_corr_keeps_the_pair_keys():
    out = split_rank_corr({"dev": [1.0, 2.0], "select": [1.0, 2.0],
                           "final": [2.0, 1.0]})
    assert set(out) == {"dev_select", "select_final", "dev_final"}
    assert out["dev_select"] == 1.0
    assert out["dev_final"] == -1.0


def test_load_ope_grid_refuses_to_mix_nuisance_protocols(tmp_path):
    from woulda_coulda.lineage import connect, init_db, record_metric, record_run
    from woulda_coulda.rank_robustness import load_ope_grid

    con = connect(tmp_path / "lin.db")
    init_db(con)
    for nuisance, value in (("in-slice", 1.0), ("crossfit:dev+select", 2.0)):
        run_id = record_run(
            con,
            config={"policy": "uniform", "estimator": "dr",
                    "nuisance": nuisance},
            seed=0, data_hash="deadbeef", dataset_id="D/test", split="final",
        )
        record_metric(con, run_id, "ope_value", value)

    assert load_ope_grid(con, "D/test")[("final", "uniform")] == {"dr": 2.0}
    legacy = load_ope_grid(con, "D/test", nuisance_prefix="in-slice")
    assert legacy[("final", "uniform")] == {"dr": 1.0}
