"""FULL prospective live gates into the real lineage DB + reports.

- systems rank corr (6 worker configs x full dev/select/final thirds)
- estimator rank corr (bandit dev/select/final draws) + risk-return table
- license check (Minari card metadata keys) + datasets-table row
Writes reports/prospective-gates.md, reports/ope-report.md,
reports/license-check.md.
"""
from pathlib import Path

import minari

from woulda_coulda.lineage import (
    LICENSE_DEFAULT,
    checkpoint,
    connect,
    init_db,
    record_dataset,
)
from woulda_coulda.minari_replay import DATASET_ID, UMAZE_V2_SHA256
from woulda_coulda.prospective import (
    estimator_rank_corr,
    format_rank,
    risk_return_table,
    systems_rank_corr,
)

ROOT = Path(__file__).resolve().parent.parent


def license_check() -> str:
    ds = minari.load_dataset(DATASET_ID)
    meta = dict(getattr(ds, "metadata", {}) or {})
    keys = sorted(meta)
    hit = [k for k in keys if "licen" in k.lower() or "copyright" in k.lower()]
    return (
        "# License check (R3): umaze-v2\n\n"
        f"- dataset: {DATASET_ID}; sha256 {UMAZE_V2_SHA256[:16]}... (full in test)\n"
        f"- minari {minari.__version__}; card metadata keys: {keys}\n"
        f"- license-like fields on card: {hit or 'NONE (README-inference caveat stands)'}\n"
        f"- applied default: {LICENSE_DEFAULT}\n"
        "- D4RL source: Fu et al. 2020 (cite fu2020d4rl); no door/* pick, "
        "no Adroit caveat needed.\n")


def main() -> None:
    con = connect()
    init_db(con)
    ds = minari.load_dataset(DATASET_ID)
    record_dataset(
        con, dataset_id=DATASET_ID, sha256=UMAZE_V2_SHA256,
        episodes=ds.total_episodes, steps=ds.total_steps,
        minari_version=minari.__version__)
    sys_out = systems_rank_corr(lineage_con=con)
    est_out = estimator_rank_corr()
    risk = risk_return_table()
    checkpoint(con)

    sp = sys_out["spearman"]
    gates = (
        "# Prospective live gates (P2 R2)\n\n"
        "## Systems rank corr (worker-count throughput, Minari splits)\n\n"
        f"- configs: {sys_out['configs']}\n"
        f"- split sha256: {sys_out.get('split_sha256', 'n/a')[:16]}...\n"
        + "".join(f"- {s}: " + ", ".join(f"{v:.0f}" for v in vals) + " t/s\n"
                  for s, vals in sys_out["values"].items())
        + f"- spearman dev/select={format_rank(sp['dev_select'])} "
        f"select/final={format_rank(sp['select_final'])} "
        f"dev/final={format_rank(sp['dev_final'])}\n"
        f"- undefined pairs: "
        f"{sys_out.get('rank_diagnostics', {}).get('undefined_pairs') or 'none'}\n"
        "- measurement: one timing per (config, split); the plan requires at"
        " least ten interleaved repeats before any throughput claim, so these"
        " ranks are diagnostic only\n\n"
        "## Estimator rank corr (|est-truth|, bandit draws)\n\n"
        f"- estimators: {est_out['estimators']}\n"
        + "".join(f"- {s}: " + ", ".join(f"{v:.4f}" for v in vals) + "\n"
                  for s, vals in est_out["values"].items())
        + "".join(f"- spearman {k}={format_rank(v)}\n"
                  for k, v in est_out["spearman"].items())
        + "\nScope: Minari-fed *policy*-value ranking is BLOCKED (no "
        "behavior pscores in umaze-v2) and NOT claimed. `n/a` means the "
        "values had no identifiable ordering on that split. If any rho ~ 0, "
        "no replay-predicts-fresh claim may be made (V4 kill honored).\n")
    (ROOT / "reports" / "prospective-gates.md").write_text(gates, encoding="utf-8")

    ope = (
        "# OPE report: bandit zoo smoke + risk-return (P2 R2)\n\n"
        "Estimators from scope-rl (DirectMethod, PerDecisionIS, "
        "DoublyRobust, SelfNormalizedDR) on 2-arm bandit truth 0.8.\n\n"
        "## Risk-return (10 seeds, n=20k)\n\n"
        "| est | mean value | std | sharpe-like mean/std |\n"
        "|---|---|---|---|\n"
        + "".join(
            f"| {e} | {r['mean']:.4f} | {r['std']:.4f} | "
            f"{r['sharpe_like']:.2f} |\n" for e, r in risk.items())
        + "\nSharpe-like = mean/std of the value estimate (higher = "
        "better risk-adjusted; field framing per SCOPE-RL paper). Exact "
        "Q + exact pscore here, so this guards comparison stability, "
        "not estimator quality under misspecification.\n")
    (ROOT / "reports" / "ope-report.md").write_text(ope, encoding="utf-8")
    (ROOT / "reports" / "license-check.md").write_text(
        license_check(), encoding="utf-8")
    print(gates)
    print(ope)


if __name__ == "__main__":
    main()
