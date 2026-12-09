"""Crop composition of W-max curtailment.

See Section 4.4.
"""

import os

import pandas as pd

from analysis.s4_1_policies import DECISION_WEEKS, HYDROGRAPH_SCENARIOS, WTP_CASES
from model.ag_opportunity_cost import ACTIVE_AG_NODES, crop_cost_spec, node_opportunity_cost_details
from model.optimize import week_to_doy
from model.settings import AF_PER_CFS_WEEK
from paths import RESULTS

WEEK_THRESHOLD_CFS = 0.01  # a week counts as curtailed above 0.01 cfs (about 0.14 AF), above solver noise
OUTPUT_DIR = os.path.join(RESULTS, "allocations")


def _stem(policy, hydrograph, label, wtp):
    return f"{policy}_{hydrograph}_{label}_{float(wtp):.2f}.csv"


def crop_rows(hydrograph, label, wtp):
    def read(kind, policy):
        return pd.read_csv(os.path.join(OUTPUT_DIR, f"season_{kind}_" + _stem(policy, hydrograph, label, wtp)))

    weekly = read("weekly", "wmax").set_index("week")
    # Costs are measured from realized Ag-max diversions, which can fall below the
    # planned Ag-max path when streamflow limits a diversion (drought).
    agmax_weekly = read("weekly", "agmax").set_index("week")
    summary = read("summary", "wmax")
    totals = {}
    for week in sorted(int(w) for w in DECISION_WEEKS):
        doy = week_to_doy(week)
        for node in ACTIVE_AG_NODES:
            wmax = node_opportunity_cost_details(node, weekly.at[week, f"actual_diversion_{node}"], doy)
            agmax = node_opportunity_cost_details(node, agmax_weekly.at[week, f"actual_diversion_{node}"], doy)
            spec = crop_cost_spec(doy, node)
            betas = dict(zip(spec["crop_names"], spec["betas"]))
            for crop in set(wmax["allocation"]) | set(agmax["allocation"]):
                x1, x0 = wmax["allocation"].get(crop, 0.0), agmax["allocation"].get(crop, 0.0)
                if x1 - x0 < -1e-6:
                    raise RuntimeError(f"Crop curtailment fell below Ag-max: {hydrograph} {wtp} w{week} {node} {crop}")
                cost = betas[crop] * (x1**2 - x0**2)
                entry = totals.setdefault((node, crop), {"cfs_weeks": 0.0, "cost": 0.0, "weeks": 0})
                entry["cfs_weeks"] += max(x1 - x0, 0.0)
                entry["cost"] += cost
                entry["weeks"] += int(x1 - x0 > WEEK_THRESHOLD_CFS)
    rows = [
        {
            "hydrograph": hydrograph,
            "WTP": float(wtp),
            "diversion": node,
            "crop": crop,
            "curtailment_af": v["cfs_weeks"] * AF_PER_CFS_WEEK,
            "opportunity_cost": v["cost"],
            "weeks_curtailed": v["weeks"],
        }
        for (node, crop), v in sorted(totals.items())
    ]
    saved = float(summary["ag_opportunity_cost"].iloc[0])
    computed = sum(r["opportunity_cost"] for r in rows)
    if abs(computed - saved) > 1e-4 * max(1.0, saved):
        raise RuntimeError(f"Crop costs {computed:.2f} differ from saved W-max cost {saved:.2f} ({hydrograph}, {wtp}).")
    return rows


def main():
    rows = []
    for hydrograph in HYDROGRAPH_SCENARIOS:
        for label, wtp in WTP_CASES.items():
            rows.extend(crop_rows(hydrograph, label, wtp))
    df = pd.DataFrame(rows)
    path = os.path.join(OUTPUT_DIR, "crop_curtailment_wmax.csv")
    df.to_csv(path, index=False)
    print(f"Saved {path}")
    share = df.groupby(["hydrograph", "WTP", "crop"])[["curtailment_af", "opportunity_cost"]].sum()
    share = share.join(share.groupby(level=[0, 1]).transform(lambda s: s / s.sum()).add_suffix("_share"))
    print(share.round(3).to_string())


if __name__ == "__main__":
    main()
