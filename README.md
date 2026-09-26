# P2 — Replay + OPE + Hyperband

Spec: `laptop-projects-research/REFINEMENT-PERSONAL-V4-2026-09-17.md` (P2 final).
Env (Linux FS per V4 infra rule): `/home/krishi/.feasibility/venvs/p2proj`.
Lineage DB default: `~/.feasibility/woulda-coulda/lineage.db` (Linux FS, WAL).
Pins: optuna==5.0.0 (fallback 4.9.0, never mix), scope-rl==0.2.1,
minari>=0.5,<0.6 + extras hf/hdf5/pillow, torch CPU first.
License default for D4RL sets: CC-BY-4.0 + cite Fu et al. 2020 (+ attribution).

## Layout

- `src/woulda_coulda/lineage.py` — SQLite store (runs/metrics/datasets, WAL,
  single-writer, idempotent reruns)
- `src/woulda_coulda/replay.py` — multiprocessing CPU replay (slice 1: synthetic)
- `tests/` — maintained suite (lineage, replay correctness + slow floor,
  Minari candidate)

## Run

```bash
/home/krishi/.feasibility/venvs/p2proj/bin/pip install -e .
/home/krishi/.feasibility/venvs/p2proj/bin/python -m pytest tests/ -m 'not slow'
/home/krishi/.feasibility/venvs/p2proj/bin/python -m pytest tests/  # incl. floor
```
