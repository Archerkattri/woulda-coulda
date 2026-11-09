# Prospective live gates (P2 R2)

## Systems rank corr (worker-count throughput, Minari splits)

- configs: [1, 2, 3, 4, 6, 8]
- split sha256: f647116975a2b783...
- dev: 30166, 62715, 91406, 72247, 95294, 91562 t/s
- select: 37571, 90909, 106351, 107823, 110399, 104051 t/s
- final: 41320, 76914, 96903, 93665, 106859, 105574 t/s
- spearman dev/select=0.771 select/final=0.771 dev/final=1.000
- undefined pairs: none
- measurement: one timing per (config, split); the plan requires at least ten interleaved repeats before any throughput claim, so these ranks are diagnostic only

## Estimator rank corr (|est-truth|, bandit draws)

- estimators: ['dm', 'pdis', 'dr', 'sndr']
- dev: 0.0000, 0.0062, 0.0048, 0.0048
- select: 0.0000, 0.0070, 0.0041, 0.0041
- final: 0.0000, 0.0052, 0.0003, 0.0003
- spearman dev_select=1.000
- spearman select_final=0.800
- spearman dev_final=0.800

Scope: Minari-fed *policy*-value ranking is BLOCKED (no behavior pscores in umaze-v2) and NOT claimed. `n/a` means the values had no identifiable ordering on that split. If any rho ~ 0, no replay-predicts-fresh claim may be made (V4 kill honored).
