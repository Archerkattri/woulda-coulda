# OPE report: bandit zoo smoke + risk-return (P2 R2)

Estimators from scope-rl (DirectMethod, PerDecisionIS, DoublyRobust, SelfNormalizedDR) on 2-arm bandit truth 0.8.

## Risk-return (10 seeds, n=20k)

| est | mean value | std | sharpe-like mean/std |
|---|---|---|---|
| dm | 0.8000 | 0.0000 | inf |
| pdis | 0.7984 | 0.0061 | 129.94 |
| dr | 0.7984 | 0.0045 | 177.46 |
| sndr | 0.7984 | 0.0045 | 177.40 |

Sharpe-like = mean/std of the value estimate (higher = better risk-adjusted; field framing per SCOPE-RL paper). Exact Q + exact pscore here, so this guards comparison stability, not estimator quality under misspecification.
