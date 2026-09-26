# Prospective live gates (P2 R2)

## Systems rank corr (worker-count throughput, Minari thirds)

- configs: [1, 2, 3, 4, 6, 8]
- dev: 16756, 23006, 28535, 49764, 51958, 67413 t/s
- select: 15280, 33541, 54741, 58971, 80060, 119439 t/s
- final: 11392, 27066, 34888, 40362, 68578, 54449 t/s
- spearman dev/select=1.000 select/final=0.943 dev/final=0.943

## Estimator rank corr (|est-truth|, bandit draws)

- estimators: ['dm', 'pdis', 'dr', 'sndr']
- dev: 0.0000, 0.0062, 0.0048, 0.0048
- select: 0.0000, 0.0070, 0.0041, 0.0041
- final: 0.0000, 0.0052, 0.0003, 0.0003
- spearman dev_select=1.000
- spearman select_final=0.800
- spearman dev_final=0.800

Scope: Minari-fed *policy*-value ranking is BLOCKED (no behavior pscores in umaze-v2) and NOT claimed. If any rho ~ 0, no replay-predicts-fresh claim may be made (V4 kill honored).
