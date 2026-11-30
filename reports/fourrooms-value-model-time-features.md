# W2 value-model experiment: step-index features

Status: **new experiment, not a gate re-run.** The 28 November gate verdict is unchanged.

- logs: per-pair behaviour mixture, alpha 0.7, 5000 episodes, base seed 21000000
- Q-hat: Ridge reward-to-go + step index, 2-fold cross-fitted
- changed factor: Q-hat feature map only
- dataset sha256: `e21b352fa0c1b7e6ca7d4cc39f07ab70f266561a8b43f85b19bdfa55d8d2b16c`

## Data path

- goal_seek/wall_follow_left / goal_seek: ESS/n 0.309 (pilot 0.309, threshold 0.10 met)
- goal_seek/wall_follow_left / wall_follow_left: ESS/n 0.557 (pilot 0.557, threshold 0.10 met)
- perturbed_goal_seek/wall_follow_right / perturbed_goal_seek: ESS/n 0.220 (pilot 0.220, threshold 0.10 met)
- perturbed_goal_seek/wall_follow_right / wall_follow_right: ESS/n 0.447 (pilot 0.447, threshold 0.10 met)

## Results

| pair | est | difference | gate SNDR | oracle | 95% interval | sign | inside |
|---|---|---:|---:|---:|---|---|---|
| `goal_seek`/`wall_follow_left` | DM | 0.0193 | — | 0.2706 | [0.2533, 0.2879] | yes | no |
| `goal_seek`/`wall_follow_left` | PDIS | 0.2970 | — | 0.2706 | [0.2533, 0.2879] | yes | no |
| `goal_seek`/`wall_follow_left` | DR | 0.1512 | — | 0.2706 | [0.2533, 0.2879] | yes | no |
| `goal_seek`/`wall_follow_left` | SNDR | 0.1810 | 0.1752 | 0.2706 | [0.2533, 0.2879] | yes | no |
| `perturbed_goal_seek`/`wall_follow_right` | DM | 0.0155 | — | 0.0611 | [0.0507, 0.0714] | yes | no |
| `perturbed_goal_seek`/`wall_follow_right` | PDIS | 0.0512 | — | 0.0611 | [0.0507, 0.0714] | yes | yes |
| `perturbed_goal_seek`/`wall_follow_right` | DR | 0.1260 | — | 0.0611 | [0.0507, 0.0714] | yes | no |
| `perturbed_goal_seek`/`wall_follow_right` | SNDR | 0.1488 | 0.1579 | 0.0611 | [0.0507, 0.0714] | yes | no |

## Reading

Neither SNDR difference landed inside its oracle interval. The predeclared reading is that the missing step index is not the explanation, so the negative result is strengthened rather than reversed.
Against the gate run, `goal_seek`/`wall_follow_left` moved +0.0058; `perturbed_goal_seek`/`wall_follow_right` moved -0.0091.
The second pair's PDIS difference happens to land inside its interval, but PDIS is a diagnostic under the ratified rule and cannot carry the reading.

SNDR is the estimator the ratified rule names, so the verdict line is the SNDR row of each pair. The gate run measured 0.1752 and 0.1579 against oracles 0.2706 and 0.0611.

