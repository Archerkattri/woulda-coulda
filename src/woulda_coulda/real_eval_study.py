"""Real-eval Hyperband study: laptop-optimal replay topology (slice 3).

Same study shape as the R1 synthetic baseline (fixed study name, TPE seed,
HyperbandPruner rungs 1/3/9/27, lineage per trial) but the eval is REAL:
Minari umaze-v2 replay throughput for a worker-count config, rung budget =
episodes replayed. The tuned knob (n_workers) is genuinely non-obvious on a
laptop: HDF5 read contention can make more workers slower.

Prospective discipline: rung episodes come from the DEV third only
(first 270 of 3834 episodes); select/final thirds are never touched here.
"""
from __future__ import annotations

import time

import optuna

from woulda_coulda.minari_replay import (
    DATASET_ID,
    UMAZE_V2_SHA256,
    run_minari_replay,
)

STUDY_NAME = "woulda-coulda-real-topology"
SEED = 123
RUNGS = (1, 3, 9, 27)
RUNG_EPS = 10  # episodes per rung unit -> 10/30/90/270 (all inside dev third)
PRUNER_KWARGS = {"min_resource": 1, "max_resource": 27, "reduction_factor": 3}
WORKER_CHOICES = (1, 2, 4, 8)


def rung_episodes(rung: int) -> list[int]:
    """First RUNG_EPS*rung episodes (dev region by construction)."""
    return list(range(RUNG_EPS * rung))


def real_eval(n_workers: int, rung: int) -> dict:
    """Throughput of a real Minari replay at rung budget. Maximize t/s."""
    return run_minari_replay(
        DATASET_ID, n_workers=n_workers, episode_indices=rung_episodes(rung)
    )


def make_study(pruner=None) -> optuna.Study:
    if pruner is None:
        pruner = optuna.pruners.HyperbandPruner(**PRUNER_KWARGS)
    return optuna.create_study(
        study_name=STUDY_NAME,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=pruner,
    )


def run_real_study(n_trials: int, lineage_con=None, pruner=None) -> dict:
    import json

    from woulda_coulda.lineage import finish_run, record_metric, record_run

    study = make_study(pruner=pruner)
    pruner_name = type(study.pruner).__name__
    pruner_json = json.dumps(
        {"name": pruner_name, **PRUNER_KWARGS}, sort_keys=True
    )

    def objective(trial: optuna.Trial) -> float:
        n_workers = trial.suggest_categorical("n_workers", list(WORKER_CHOICES))
        score, wall = 0.0, 0.0
        for rung in RUNGS:
            out = real_eval(n_workers, rung)
            score, wall = out["trans_per_sec"], out["wall_secs"]
            trial.report(score, rung)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("wall_secs", wall)
        return score

    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)
    study_wall = time.time() - t0
    n_pruned = sum(
        1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED
    )
    if lineage_con is not None:
        for t in study.trials:
            state = "pruned" if t.state == optuna.trial.TrialState.PRUNED else "ok"
            run_id = record_run(
                lineage_con, config={"n_workers": t.params["n_workers"]},
                seed=t.number, data_hash=UMAZE_V2_SHA256,
                dataset_id=DATASET_ID, split="dev", status=state,
                optuna_version=optuna.__version__, study_name=STUDY_NAME,
                trial_number=t.number, pruner_json=pruner_json)
            if t.value is not None:
                record_metric(lineage_con, run_id, "objective", t.value)
                record_metric(
                    lineage_con, run_id, "wall_secs",
                    float(t.user_attrs.get("wall_secs", 0.0)))
            finish_run(lineage_con, run_id, status=state)
    best = study.best_trial
    return {
        "study_name": STUDY_NAME,
        "optuna_version": optuna.__version__,
        "pruner": pruner_name,
        "n_trials": n_trials,
        "n_pruned": n_pruned,
        "best_value": best.value,
        "best_params": best.params,
        "study_wall_secs": study_wall,
    }
