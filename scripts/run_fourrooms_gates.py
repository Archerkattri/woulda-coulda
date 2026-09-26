"""FULL fourrooms policy-rank gates into the real lineage DB.

Policy ranks by DR value on dev/select/final thirds (uniform-pscore OPE
on real MiniGrid data) + full estimator x policy value table.
Writes reports/fourrooms-ope.md + datasets-table row. ~5-15 min.
"""
from pathlib import Path

import minari

from woulda_coulda.lineage import (
    checkpoint,
    connect,
    init_db,
    record_dataset,
)
from woulda_coulda.minari_ope import (
    DATASET_ID,
    DATASET_SHA256,
    policy_rank_corr,
)
from woulda_coulda.prospective import dev_select_final

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    con = connect()
    init_db(con)
    ds = minari.load_dataset(DATASET_ID)
    record_dataset(
        con, dataset_id=DATASET_ID, sha256=DATASET_SHA256,
        episodes=ds.total_episodes, steps=ds.total_steps,
        minari_version=minari.__version__)
    splits = dev_select_final(ds.total_episodes)
    out = policy_rank_corr(splits, lineage_con=con)
    checkpoint(con)

    sp = out["spearman"]
    min_rho = min(sp.values())
    if min_rho < 0.2:
        verdict = "KILL: rank corr ~ 0, no claim (V4 kill honored)"
    elif min_rho < 0.7:
        verdict = "WEAK: no replay-predicts-fresh policy claim supported"
    else:
        verdict = "PASS: ranks replicate across thirds"
    worst = max(
        (abs(out["full"][s][p]["dr"]), s, p)
        for s in ("dev", "select", "final") for p in out["policies"])
    dr_flag = (
        f"max|DR|={worst[0]:.3f} at ({worst[1]}, {worst[2]})"
        + (" — EXPLOSION (|DR|>1 on [0,~1]-bounded returns; classic "
           "long-horizon IS variance, SNDR/DM stay contained)"
           if worst[0] > 1 else ""))
    lines = [
        "# Fourrooms policy-rank OPE gates (real data, known pscores)",
        "",
        f"- dataset: {DATASET_ID} (behavior uniform over 7 actions, "
        "pscore=1/7 verified from data)",
        f"- splits: { {s: len(v) for s, v in splits.items()} } episodes",
        f"- policies: {out['policies']}",
        "- DR values per split: "
        + "; ".join(f"{s}=" + ",".join(f"{v:.5f}" for v in vals)
                    for s, vals in out["values"].items()),
        f"- spearman dev/select={sp['dev_select']:.3f} "
        f"select/final={sp['select_final']:.3f} dev/final={sp['dev_final']:.3f}",
        f"- gate bands: kill<0.2, weak<0.7, pass>=0.7 -> {verdict}",
        f"- DR variance flag: {dr_flag}",
        "",
        "## Full estimator x policy values",
        "",
        "| split | policy | dm | pdis | dr | sndr |",
        "|---|---|---|---|---|---|",
    ]
    for s in ("dev", "select", "final"):
        for p in out["policies"]:
            e = out["full"][s][p]
            lines.append(
                f"| {s} | {p} | {e['dm']:.5f} | {e['pdis']:.5f} | "
                f"{e['dr']:.5f} | {e['sndr']:.5f} |")
    lines += [
        "",
        "Notes: rewards are sparse (3.1% nonzero episodes); Q-hat is "
        "per-split Ridge reward-to-go (no cross-split leakage); variable "
        "lengths padded to T=100 with IS weight exactly 1 (see module "
        "docstring for the exactness argument). If rho ~ 0, no "
        "replay-predicts-fresh policy claim may be made (V4 kill honored).",
        "",
    ]
    rep = "\n".join(lines)
    (ROOT / "reports" / "fourrooms-ope.md").write_text(rep)
    print(rep)


if __name__ == "__main__":
    main()
