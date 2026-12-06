# Woulda-Coulda

**Test whether logged reinforcement-learning episodes are enough to trust a policy comparison.**

Woulda-Coulda is a CPU-based research toolkit for replaying episodes, comparing off-policy estimators, and checking their conclusions against held-out data or simulator rollouts. It records experiment inputs and run provenance in SQLite so you can trace a result back to how it was produced.

[Quick start](#quick-start) · [What the experiments found](#what-the-experiments-found) · [Policy-bank design](docs/W2-POLICY-BANK.md)

## Quick start

From the repository root, create a Python 3.12+ virtual environment and activate it:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, run `.venv\Scripts\Activate.ps1` in place of the `source` command before the install and test commands.

```bash
python -m pip install -e ".[test]"
python -m pytest tests/test_replay.py -q -m "not slow"
```

This synthetic smoke test needs no dataset download. It checks that two workers process 10,000 transitions and report a valid checksum, throughput, and peak memory.

For the experiment stack, install `.[test,hpo,minari,ope,sim]` instead. Some Minari workflows require separately downloaded datasets. Check the relevant report before rerunning a study: runners can regenerate tracked reports in place. See the [dependency lock](requirements.lock) for the recorded environment.

## What you can do

| Task | Start here |
|---|---|
| Measure multiprocess replay throughput and peak memory | [Synthetic replay](src/woulda_coulda/replay.py) and [Minari replay](src/woulda_coulda/minari_replay.py) |
| Compare direct method, per-decision importance sampling, doubly robust, and self-normalized doubly robust estimates | [FourRooms OPE](src/woulda_coulda/minari_ope.py) |
| Check whether replay rankings hold up on held-out episodes | [Prospective split and rank checks](src/woulda_coulda/prospective.py) |
| Compare Hyperband with unpruned search under the same budget | [Replay tuning study](reports/slice3-delta.md) |
| Trace runs, metrics, and repeated attempts | [SQLite lineage](src/woulda_coulda/lineage.py) |

## What the experiments found

| Experiment | Recorded result |
|---|---|
| [FourRooms rank check](reports/fourrooms-ope.md) | **Weak.** The earlier four-policy smoke study reports self-normalized doubly robust rank correlations of 0.60, 0.80, and 0.80 across its three splits. These values are not results for the later nine-policy W2 bank. |
| [FourRooms mixture-logger comparison](reports/fourrooms-mixture-gate.md) | **Failed the acceptance rule.** Both estimated gaps had the right sign but missed their simulator-oracle intervals, despite passing the logging checks. |
| [FourRooms single-policy logger](reports/fourrooms-pairwise-gate.md) | **Failed the gate.** The reported estimators got both signs right but underestimated the gaps. |
| [Value model with the step index](reports/fourrooms-value-model-time-features.md) | **Did not change the verdict.** Adding the step index moved both SNDR gaps by about a tenth of their size; both stayed outside their oracle intervals. |
| [Hyperband vs. unpruned search](reports/slice3-delta.md) | Both selected two workers. The study did not establish a pruning advantage. |

The FourRooms pairwise verdict covers **two comparisons**, not the entire nine-policy bank. At horizon 100, uniform logging gave several policies an effective sample size near one; see the [overlap study](reports/fourrooms-overlap-horizon.md). The value-model experiment was preregistered before it ran and ruled out the missing time feature as the explanation; it did not reopen the gate. The toolkit diagnoses these failures; it does not establish that replay predicts fresh performance or introduce a new OPE method.

## Verification and reproducibility

The [CI workflow](.github/workflows/ci.yml) checks source syntax, package installation, and an installed-package lineage round-trip. It does not run the full experiment suite. The default suite excludes the hardware-sensitive replay check, so `python -m pytest -q` stays a correctness run on any machine; run that check separately with `python -m pytest tests/test_replay.py -q -m slow`. It scores two things on the same run: 8-worker scaling against a 1-worker reference on the same machine, which is the signal that a harness regression collapses towards 1.0 (the bar is 2x rather than linear speedup, because a 2-performance-core laptop or a shared machine cannot deliver more), and the published 200,000 transitions/s floor, measured as the best of three attempts so a busy machine does not decide the verdict. Machines with fewer than four logical CPUs skip the scaling check instead of failing it.

For the recorded results, start with the [policy-bank design](docs/W2-POLICY-BANK.md), [mixture-gate data](reports/fourrooms-mixture-gate.json), and [simulator validation](reports/fourrooms-simulator-validation.md). Some historical timing results lack their original SQLite snapshot and cannot be independently reconstructed from it. External datasets have separate terms; see the [dataset license notes](reports/license-check.md).

## License and citation

Code: [MIT](LICENSE). Cite Krishi Attri (2026), *Woulda-Coulda: replay reliability and off-policy evaluation with prospective gates*, [GitHub](https://github.com/Archerkattri/woulda-coulda).
