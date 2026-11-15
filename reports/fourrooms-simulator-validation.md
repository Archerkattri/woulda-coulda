# FourRooms simulator validation (W2)

Status: **PASS** — exact replay of 10174/10174 logged episodes.

## What was checked

The pinned simulator is reset with the same seed as the logged episode and driven with the logged actions. A match requires the full observation stream, the direction stream, the reward stream and the termination step to be identical; the digest covers every 7x7x3 frame.

- episodes checked: 10174 of 10174
- observation-stream matches: 10174/10174
- direction-stream matches: 10174/10174
- reward-stream matches: 10174/10174
- length matches: 10174/10174
- mismatches: 0

## Pinned environment

- `minigrid==2.3.1`
- `gymnasium==1.4.0`
- env id `MiniGrid-FourRooms-v0`, `max_steps=100`
- the dataset's generation script pins `minigrid==2.3.1`; 2.3.1 and 3.2.0 produce identical observations here (checked separately)

## Seeds

- dataset reset seeds: legacy `RandomState(42)` stream, one draw per episode (reproduced exactly)
- oracle rollout seeds: `20261111` .. `20266110`
- overlap between the checked dataset seeds and the oracle seeds: 0

## Scope

This validates the environment semantics for the checked episodes. It does not validate the dataset's provenance, licensing or the behaviour-policy claim, and it is not a statement about other FourRooms variants. Exact replay is possible because MiniGrid is deterministic given the reset seed and actions; it would not be available for a stochastic environment without a recorded seed.

## Reproduce

```
python scripts/export_fourrooms_replay_fixture.py
python scripts/validate_fourrooms_simulator.py
```
