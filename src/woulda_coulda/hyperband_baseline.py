"""Optuna HyperbandPruner baseline (V4 R1).

Fixed study name, keyword args, exact optuna version in lineage (v5 rules).
Objective is a deterministic synthetic replay-config eval with a real
optimum so pruning matters; the expensive real replay_eval plugs into
the same rung loop in slice 3.
"""
from __future__ import annotations

import hashlib

import numpy as np
import optuna

STUDY_NAME = "woulda-coulda-hyperband-baseline"
SEED = 123
N_TRIALS_FULL = 120
RUNGS = (1, 3, 9, 27)
PRUNER_KWARGS = {"min_resource": 1, "max_resource": 27, "reduction_factor": 3}


def synthetic_eval(cfg: dict, budget: int, seed: int) -> float:
    """Deterministic bell around log10(lr)=-3, depth=4; noise shrinks w/ budget."""
    blob = repr((sorted(cfg.items()), budget, seed)).encode()
    rng = np.random.default_rng(int(hashlib.sha256(blob).hexdigest()[:8], 16))
    signal = -((np.log10(cfg["lr"]) + 3.0) ** 2 + (cfg["depth"] - 4.0) ** 2 / 10.0)
    return float(signal + rng.normal() / np.sqrt(budget))


def make_study() -> optuna.Study:
    return optuna.create_study(
        study_name=STUDY_NAME,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.HyperbandPruner(**PRUNER_KWARGS),
    )


def run_baseline(n_trials: int, lineage_con=None) -> dict:
    import json

    from woulda_coulda.lineage import finish_run, record_metric, record_run

    study = make_study()
    pruner_json = json.dumps({"name": "HyperbandPruner", **PRUNER_KWARGS}, sort_keys=True)

    def objective(trial: optuna.Trial) -> float:
        cfg = {
            "lr": trial.suggest_float("lr", 1e-5, 1e-1, log=True),
            "depth": trial.suggest_int("depth", 1, 6),
        }
        score = 0.0
        for rung in RUNGS:
            score = synthetic_eval(cfg, budget=rung, seed=trial.number)
            trial.report(score, rung)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return score

    study.optimize(objective, n_trials=n_trials)
    n_pruned = sum(1 for t in study.trials
                   if t.state == optuna.trial.TrialState.PRUNED)
    if lineage_con is not None:
        for t in study.trials:
            state = "pruned" if t.state == optuna.trial.TrialState.PRUNED else "ok"
            run_id = record_run(
                lineage_con, config={"lr": t.params["lr"], "depth": t.params["depth"]},
                seed=t.number, data_hash="synthetic-hyperband-v1",
                dataset_id="synthetic", split="dev", status=state,
                optuna_version=optuna.__version__, study_name=STUDY_NAME,
                trial_number=t.number, pruner_json=pruner_json)
            if t.value is not None:
                record_metric(lineage_con, run_id, "objective", t.value)
            finish_run(lineage_con, run_id, status=state)
    best = study.best_trial
    return {
        "study_name": STUDY_NAME,
        "optuna_version": optuna.__version__,
        "n_trials": n_trials,
        "n_pruned": n_pruned,
        "best_value": best.value,
        "best_params": best.params,
    }
