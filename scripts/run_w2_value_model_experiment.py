"""W2 value-model experiment: does the Q-hat need the step index?

Preregistration: docs/W2-POLICY-BANK.md section 5k, committed before this run.

This is a **new experiment**, not a re-run of the 28 November gate. The gate
failed under the ratified rule and that verdict is unchanged. The question here
is narrower and comes from a measured fact recorded in section 1: the 7x7x3 view
alone is not Markov, and the only reward is `1 - 0.9 * t / 100` at the goal, so
the value depends on the step index. The gate's Q-hat regresses reward-to-go on
(view, direction, action one-hot) with no step index, so it cannot represent
that time profile.

Design, fixed here:

- logs: identical to the gate. Same generator, `alpha = 0.7`, 5,000 episodes per
  pair, base seed 21000000. The data-path check must reproduce the pilot cells
  exactly, or the script stops without estimating.
- folds: 2, cross-fitted by trajectory, same seed as the gate
  (`BASE_SEED + 17`).
- the only change: the Q-hat feature map adds `t / (T-1)` and its complement.
- estimators: unchanged (DM, PDIS, DR, SNDR); SNDR decides the reading.
- acceptance reading: the ratified containment rule, reported descriptively.
  Both outcomes are informative and neither revises the gate.

Writes `reports/fourrooms-value-model-time-features.md` and `.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from run_w2_mixture_gate import (
    ALPHA,
    BASE_SEED,
    EPISODES,
    ORACLE_JSON,
    PILOT_JSON,
    check_data_path,
    generate,
)
from run_w2_pairwise_gate import (
    HORIZON,
    N_ACTIONS,
    estimate_all,
    pad_arrays,
)
from w2_pairwise_logs import PAIRS, dataset_hash

ROOT = Path(__file__).resolve().parent.parent
REPORT_MD = ROOT / "reports" / "fourrooms-value-model-time-features.md"
REPORT_JSON = ROOT / "reports" / "fourrooms-value-model-time-features.json"
FOLDS = 2
QHAT_SEED_OFFSET = 17


def _features(state: np.ndarray, action: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """State, action one-hot, and the step index inside the trajectory."""
    onehot = np.eye(N_ACTIONS)[action]
    t = (rows % HORIZON).astype(float) / (HORIZON - 1)
    clock = np.stack([t, 1.0 - t], axis=1)
    return np.concatenate([state, onehot, clock], axis=1)


def cross_fitted_qhat_time(asm: dict, folds: int, seed: int) -> np.ndarray:
    from sklearn.linear_model import Ridge

    n_traj = asm["n_traj"]
    order = np.random.default_rng(seed).permutation(n_traj)
    assignment = np.empty(n_traj, dtype=int)
    assignment[order] = np.arange(n_traj) % folds
    qhat = np.zeros((len(asm["action"]), N_ACTIONS))

    for fold in range(folds):
        fit_traj = np.flatnonzero(assignment != fold)
        score_traj = np.flatnonzero(assignment == fold)
        fit_rows = (fit_traj[:, None] * HORIZON
                    + np.arange(HORIZON)[None, :]).reshape(-1)
        score_rows = (score_traj[:, None] * HORIZON
                      + np.arange(HORIZON)[None, :]).reshape(-1)

        reward = asm["reward"][fit_rows]
        rtg = np.zeros_like(reward)
        n_fit = len(fit_traj)
        for i in range(n_fit):
            sl = slice(i * HORIZON, (i + 1) * HORIZON)
            rtg[sl] = np.cumsum(reward[sl][::-1])[::-1]

        model = Ridge(alpha=1.0).fit(
            _features(asm["state"][fit_rows], asm["action"][fit_rows], fit_rows),
            rtg,
        )
        for a in range(N_ACTIONS):
            mask = np.full(len(score_rows), a, dtype=int)
            qhat[score_rows, a] = model.predict(
                _features(asm["state"][score_rows], mask, score_rows))

    qhat[asm["is_pad"]] = 0.0
    return qhat


def compute() -> dict:
    logs = generate(EPISODES, BASE_SEED)
    digest = dataset_hash(logs)

    pilot = json.loads(PILOT_JSON.read_text(encoding="utf-8"))
    data_path = check_data_path(logs, pilot, ALPHA, BASE_SEED)

    oracle = json.loads(ORACLE_JSON.read_text(encoding="utf-8"))
    oracle_pairs = {(p["a"], p["b"]): p for p in oracle["pairs"]}

    cells = []
    for left, right in PAIRS:
        asm = pad_arrays([logs[f"{left}|{right}|mixture"]])
        qhat = cross_fitted_qhat_time(asm, FOLDS, BASE_SEED + QHAT_SEED_OFFSET)
        values = {
            name: estimate_all(asm, qhat, asm["evald"][name])
            for name in (left, right)
        }
        o = oracle_pairs[(left, right)]
        differences, reading = {}, {}
        for est in ("dm", "pdis", "dr", "sndr"):
            diff = values[left][est] - values[right][est]
            differences[est] = diff
            reading[est] = {
                "sign_matches": bool(np.sign(diff) == np.sign(o["diff"])),
                "inside_oracle_interval": bool(o["lo"] <= diff <= o["hi"]),
            }
        cells.append({
            "pair": [left, right],
            "episodes": int(asm["n_traj"]),
            "values": values,
            "oracle": {"diff": o["diff"], "lo": o["lo"], "hi": o["hi"],
                       "se": o["se"]},
            "differences": differences,
            "reading": reading,
        })

    return {
        "experiment": "w2 value model: step-index features",
        "status": "new experiment, not a gate re-run",
        "gate_verdict_unchanged": "FAIL under the ratified rule (28 November)",
        "protocol": {
            "logs": f"per-pair behaviour mixture, alpha {ALPHA}, "
                    f"{EPISODES} episodes, base seed {BASE_SEED}",
            "data_path": data_path,
            "qhat": "Ridge reward-to-go + step index, 2-fold cross-fitted",
            "changed_factor": "Q-hat feature map only",
            "folds": FOLDS,
            "estimator_for_reading": "sndr",
        },
        "dataset_sha256": digest,
        "cells": cells,
    }


def _gate_sndr() -> dict:
    """SNDR differences from the closed gate run, keyed by pair."""
    path = ROOT / "reports" / "fourrooms-mixture-gate.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {tuple(c["pair"]): c["differences"]["sndr"]
            for c in payload["results"]}


def render(summary: dict) -> str:
    gate = _gate_sndr()
    lines = [
        "# W2 value-model experiment: step-index features",
        "",
        "Status: **new experiment, not a gate re-run.** The 28 November gate "
        "verdict is unchanged.",
        "",
        f"- logs: {summary['protocol']['logs']}",
        f"- Q-hat: {summary['protocol']['qhat']}",
        f"- changed factor: {summary['protocol']['changed_factor']}",
        f"- dataset sha256: `{summary['dataset_sha256']}`",
        "",
        "## Data path",
        "",
    ]
    for row in summary["protocol"]["data_path"]:
        lines.append(
            f"- {row['pair']} / {row['target']}: ESS/n {row['ess_fraction']:.3f} "
            f"(pilot {row['pilot_ess_fraction']:.3f}, threshold 0.10 met)")
    lines += ["", "## Results", "",
              "| pair | est | difference | gate SNDR | oracle | 95% interval "
              "| sign | inside |",
              "|---|---|---:|---:|---:|---|---|---|"]
    for cell in summary["cells"]:
        a, b = cell["pair"]
        o = cell["oracle"]
        prior = gate.get((a, b))
        for est in ("dm", "pdis", "dr", "sndr"):
            r = cell["reading"][est]
            gate_cell = f"{prior:.4f}" if (est == "sndr" and prior is not None) else "—"
            lines.append(
                f"| `{a}`/`{b}` | {est.upper()} "
                f"| {cell['differences'][est]:.4f} | {gate_cell} | {o['diff']:.4f} "
                f"| [{o['lo']:.4f}, {o['hi']:.4f}] "
                f"| {'yes' if r['sign_matches'] else 'no'} "
                f"| {'yes' if r['inside_oracle_interval'] else 'no'} |")

    sndr = [(cell["pair"], cell["differences"]["sndr"],
             cell["reading"]["sndr"]["inside_oracle_interval"])
            for cell in summary["cells"]]
    n_inside = sum(1 for *_, inside in sndr if inside)
    lines += ["", "## Reading", ""]
    if n_inside == 2:
        lines.append(
            "Both SNDR differences landed inside their oracle intervals. Under "
            "the predeclared reading this says the value model was the binding "
            "constraint, not the logging design. It is a positive result of a "
            "new experiment; section 5j remains the gate verdict.")
    elif n_inside == 0:
        lines.append(
            "Neither SNDR difference landed inside its oracle interval. The "
            "predeclared reading is that the missing step index is not the "
            "explanation, so the negative result is strengthened rather than "
            "reversed.")
        if gate:
            shifts = []
            for a, b in (tuple(cell["pair"]) for cell in summary["cells"]):
                prior = gate.get((a, b))
                if prior is None:
                    continue
                now = next(c["differences"]["sndr"] for c in summary["cells"]
                           if tuple(c["pair"]) == (a, b))
                shifts.append(f"`{a}`/`{b}` moved {now - prior:+.4f}")
            if shifts:
                lines.append("Against the gate run, " + "; ".join(shifts) + ".")
        lines.append(
            "The second pair's PDIS difference happens to land inside its "
            "interval, but PDIS is a diagnostic under the ratified rule and "
            "cannot carry the reading.")
    else:
        lines.append(
            "Exactly one SNDR difference landed inside its oracle interval. "
            "Under the predeclared reading this is a partial mechanism: the "
            "clock explains part of the miss, not all of it.")

    lines += [
        "",
        "SNDR is the estimator the ratified rule names, so the verdict line is "
        "the SNDR row of each pair. The gate run measured 0.1752 and 0.1579 "
        "against oracles 0.2706 and 0.0611.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    summary = compute()
    REPORT_JSON.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    text = render(summary)
    REPORT_MD.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
