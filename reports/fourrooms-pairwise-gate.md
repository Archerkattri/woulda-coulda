# W2 gate: does OPE order the declared pairs correctly?

Status: **the gate, run on the declared pairwise dataset.** It is a partial order on two pairs, not a ranking of the nine-member bank.

- 5000 episodes per log, pooled per pair, seed `21000000`
- dataset sha256 `ab6b2d7ef65fc4fcb9ee9f8fe364534d606995949baa7739bd4e931482fb7f9a` (verified against `reports/fourrooms-pairwise-logs.json` before estimating)
- gate estimator: `sndr`; acceptance: sign matches the oracle and the estimate lies inside the oracle's simultaneous 95% interval
- Q-hat: Ridge reward-to-go, 2-fold cross-fitted by trajectory

## Estimated values

| pair | policy | DM | PDIS | DR | SNDR |
|---|---|---:|---:|---:|---:|
| `goal_seek`/`wall_follow_left` | `goal_seek` | 0.0868 | 0.1622 | 0.2528 | 0.2721 |
| `goal_seek`/`wall_follow_left` | `wall_follow_left` | 0.0620 | 0.0191 | 0.0310 | 0.0268 |
| `perturbed_goal_seek`/`wall_follow_right` | `perturbed_goal_seek` | 0.0279 | 0.0487 | 0.0625 | 0.0675 |
| `perturbed_goal_seek`/`wall_follow_right` | `wall_follow_right` | 0.0218 | 0.0162 | 0.0212 | 0.0209 |

## Pair differences and the gate

| pair | estimator | estimate | oracle | oracle 95% | sign | inside | passes |
|---|---|---:|---:|---|---|---|
| `goal_seek`/`wall_follow_left` | `dm` | 0.0248 | 0.2706 | [0.2533, 0.2879] | yes | no | fail |
| `goal_seek`/`wall_follow_left` | `pdis` | 0.1430 | 0.2706 | [0.2533, 0.2879] | yes | no | fail |
| `goal_seek`/`wall_follow_left` | `dr` | 0.2218 | 0.2706 | [0.2533, 0.2879] | yes | no | fail |
| `goal_seek`/`wall_follow_left` | `sndr` | 0.2453 | 0.2706 | [0.2533, 0.2879] | yes | no | fail |
| `perturbed_goal_seek`/`wall_follow_right` | `dm` | 0.0061 | 0.0611 | [0.0507, 0.0714] | yes | no | fail |
| `perturbed_goal_seek`/`wall_follow_right` | `pdis` | 0.0325 | 0.0611 | [0.0507, 0.0714] | yes | no | fail |
| `perturbed_goal_seek`/`wall_follow_right` | `dr` | 0.0413 | 0.0611 | [0.0507, 0.0714] | yes | no | fail |
| `perturbed_goal_seek`/`wall_follow_right` | `sndr` | 0.0466 | 0.0611 | [0.0507, 0.0714] | yes | no | fail |

## Verdict

- Gate estimator `sndr`: **FAIL**.
- By estimator: `dm` fail, `pdis` fail, `dr` fail, `sndr` fail.

## Reading

The acceptance rule is strict on purpose: the oracle interval is the simultaneous one over all 36 pairs, so an estimate must be close to the true difference, not merely on the right side of zero. A pair can pass the sign test and still fail the interval test.

The pairs are nested fallbacks, so this is the easiest case in the bank. A pass is a lower bound on difficulty: it says the stack orders two structurally nested pairs, and nothing about the other seven members.

## What this does not establish

- Nothing about a nine-member ranking. Only two pairs were declared, and only they are reported.
- Nothing about coverage of the estimator's own uncertainty: the acceptance compares a point estimate to an oracle interval, it does not test the OPE interval.
- Nothing about other datasets, horizons or logging policies.
