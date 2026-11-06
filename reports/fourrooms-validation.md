# Fourrooms validation: rank robustness + uniform-policy check

- data: D4RL/minigrid/fourrooms-random-v0 sha 579acffbdc615f05...; values read from lineage (48 ope_value rows), not recomputed
- split: seeded whole-episode permutation, sha256 e874967ffa92b263...
- split empirical mean returns: dev=0.01787, select=0.02065, final=0.01676

## Policy-rank replication per estimator (Spearman)

| est | dev/select | select/final | dev/final | min | undefined | max tie frac |
|---|---|---|---|---|---|---|
| dm | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0.000 |
| dr | 0.600 | 0.800 | 0.800 | 0.600 | 0 | 0.000 |
| pdis | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0.167 |
| sndr | 0.600 | 0.800 | 0.800 | 0.600 | 0 | 0.000 |

## Uniform-policy validity (PDIS must equal; SNDR/DR via Q-hat)

| est | dev | select | final | std | max|dev-mean| |
|---|---|---|---|---|---|
| dm | 0.006829 | 0.007210 | 0.006336 | 0.000358 | 1.34e-02 |
| dr | 0.017815 | 0.020630 | 0.016648 | 0.001672 | 1.12e-04 |
| pdis | 0.017867 | 0.020653 | 0.016759 | 0.001638 | 6.94e-18 |
| sndr | 0.017815 | 0.020630 | 0.016648 | 0.001672 | 1.12e-04 |

Reading: PDIS must equal the split empirical means to machine
precision (padding/pscore/eval-dist plumbing valid). SNDR/DR
deviate only through the Q-hat control variate; DM sits below both
because a Ridge reward-to-go fit underfits sparse rewards.

Ranks are reported as `n/a` together with the undefined-pair count:
a split whose values are constant has no identifiable ordering, and
the old helper's 1.0 there was an artifact, not agreement. The
max-tie-fraction column shows how much of a row's agreement can come
from ties rather than signal; PDIS values contain exact zeros for
policies that never reach a goal, so a 1.000 there is not evidence of
an informative ranking.

The bottleneck in this dataset is SIGNAL (sparse rewards, four
coarse policies), not estimator choice: informative policy ranks
stay weak. The W1/W2 release claim remains engineering-only.
