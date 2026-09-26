# Fourrooms validation: rank robustness + uniform-policy check

- data: D4RL/minigrid/fourrooms-random-v0 sha 579acffbdc615f05...; values read from lineage (48 ope_value rows), not recomputed
- split empirical mean returns: dev=0.01929, select=0.01636, final=0.01963

## Policy-rank replication per estimator (Spearman)

| est | dev/select | select/final | dev/final | min |
|---|---|---|---|---|
| dm | 0.800 | 0.400 | 0.800 | 0.400 |
| dr | 0.400 | 0.400 | 1.000 | 0.400 |
| pdis | 0.816 | 0.816 | 1.000 | 0.816 |
| sndr | 0.000 | 0.400 | 0.800 | 0.000 |

## Uniform-policy validity (PDIS must equal; SNDR/DR via Q-hat)

| est | dev | select | final | std | max|dev-mean| |
|---|---|---|---|---|---|
| dm | 0.007338 | 0.005893 | 0.007454 | 0.000710 | 1.22e-02 |
| dr | 0.019320 | 0.016398 | 0.019435 | 0.001405 | 1.94e-04 |
| pdis | 0.019291 | 0.016359 | 0.019629 | 0.001468 | 3.47e-18 |
| sndr | 0.019320 | 0.016398 | 0.019435 | 0.001405 | 1.94e-04 |

Reading: PDIS matches split means to 3e-18 (machine precision) ->
the padding/pscore/eval-dist machinery is end-to-end valid.
SNDR/DR deviate ~2e-4 via Q-hat control variates (expected). DM sits
far below (Ridge Q-hat underfits sparse rewards). PDIS ranks
replicate best (min 0.816) but TRIVIALLY: fixed-policy values
are ~0 ties, so the tie structure dominates, not signal. SNDR
(min 0.0) and DR/DM (min 0.4) do not replicate. No estimator
replicates INFORMATIVE policy ranks: the bottleneck is SIGNAL
(3.1% nonzero, 4 coarse policies), not estimator choice. WEAK
verdict stands, now estimator-robust.
