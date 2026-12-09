"""Rerun the policies with pear response ratio r = 1.

See Appendix A.6 and Table A10. Writes results/pear_ratio/.
"""

from __future__ import annotations

import pandas as pd

import analysis.s4_1_policies as da
import model.ag_opportunity_cost as ag
from data_prep.s3_4_crop_costs import build_table
from model.curtailment import CurtailmentTiming
from model.derivatives import build_agmax_context
from model.settings import AF_PER_CFS_WEEK, SHARE_START_WEEK
from paths import INFO_FLEX_DIR, RESULTS, WTP_DIR

PEAR_RATIO = 1.0
OUT_DIR = RESULTS / "pear_ratio"
POLICIES = ("wmax", "nmax", "mifr")


def _tag(policy: str, hydrograph: str, label: str, wtp: float) -> str:
    return f"{policy}_{hydrograph}_{label}_{wtp:.2f}"


def _outcomes(directory, hydrograph: str, label: str, wtp: float) -> dict:
    """W-max augmentation, abundance gain and GFR, and N-max/MIFR GFR."""
    out = {}
    for policy in POLICIES:
        tag = _tag(policy, hydrograph, label, wtp)
        s = pd.read_csv(directory / f"season_summary_{tag}.csv").iloc[0]
        if policy == "wmax":
            wk = pd.read_csv(directory / f"season_weekly_{tag}.csv")
            aug = sum(wk[f"augmentation_{z}"].sum() for z in ag.ACTIVE_AG_NODES)
            out["wmax_af"] = aug * AF_PER_CFS_WEEK
            out["wmax_delta_n"] = s["benefit_gain_from_agmax"] / wtp
            out["wmax_gfr"] = s["gains_from_reallocation"]
        else:
            out[f"{policy}_gfr"] = s["gains_from_reallocation"]
    return out


def run() -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lookup = OUT_DIR / "ac_lookup_pear_ratio.csv"
    build_table(pear_ratio=PEAR_RATIO).round(2).to_csv(lookup, index=False)  # same rounding as ac_lookup.csv
    ag.use_cost_lookup(lookup)
    try:
        for hydrograph in da.HYDROGRAPH_SCENARIOS:
            reference = build_agmax_context(hydrograph)["agmax_diversion_path"]
            timing = CurtailmentTiming("fixed_share", SHARE_START_WEEK, reference)
            for label, wtp in da.WTP_CASES.items():
                for policy in POLICIES:
                    out = da.run_seasonal_simulation(
                        WTP=wtp, policy=policy, hydrograph=hydrograph, wtp_label=label,
                        output_dir=str(OUT_DIR / "allocations"),
                    )
                    if not out["result"]["success"]:
                        print(f"WARNING: {policy}/{hydrograph}/{label}: {out['result']['message']}")
                da.run_seasonal_simulation(
                    WTP=wtp, policy="wmax", hydrograph=hydrograph, wtp_label=label,
                    output_dir=str(OUT_DIR / "fixed_share"), curtailment=timing,
                )
    finally:
        ag.use_cost_lookup()

    base_fixed = pd.read_csv(INFO_FLEX_DIR / "fullseason" / "fullseason_comparison.csv")
    base_fixed = base_fixed.set_index(["hydrograph", "wtp"])["fixed_share_pct_of_weekly"]
    rows = []
    for hydrograph in da.HYDROGRAPH_SCENARIOS:
        for label, wtp in da.WTP_CASES.items():
            for case, directory in (("baseline", WTP_DIR), ("pear_ratio", OUT_DIR / "allocations")):
                row = {"hydrograph": hydrograph, "wtp": label, "WTP": wtp, "case": case}
                row.update(_outcomes(directory, hydrograph, label, wtp))
                if case == "baseline":
                    row["fixed_share_pct"] = base_fixed[(hydrograph, label)]
                else:
                    fixed = pd.read_csv(
                        OUT_DIR / "fixed_share" / f"season_summary_{_tag('wmax', hydrograph, label, wtp)}.csv"
                    ).iloc[0]["gains_from_reallocation"]
                    # A negative gain is reported as zero share (Ag-max), as in s4_5_fixed_share.
                    row["fixed_share_pct"] = 100 * max(fixed, 0.0) / row["wmax_gfr"]
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "comparison.csv", index=False)
    print(table.round(2).to_string(index=False))
    return table


if __name__ == "__main__":
    run()
