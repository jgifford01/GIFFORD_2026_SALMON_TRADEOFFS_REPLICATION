"""Weekly, June-start and fixed-share W-max, and the weekly vs fixed-share comparison.

See Section 4.5, Appendix A.2 (Eq. A15) and Table A1.

Usage:
    python -m analysis.s4_5_fixed_share [--check]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import analysis.s4_1_policies as da
from analysis.s4_5_information_value import INFORMATION_ORDER, compute_results
from model.ag_opportunity_cost import ACTIVE_AG_NODES
from model.curtailment import CurtailmentTiming, MODES
from model.derivatives import build_agmax_context
from model.settings import AF_PER_CFS_WEEK, SHARE_START_WEEK
from paths import INFO_FLEX_DIR, WTP_DIR

POLICY = "wmax"
DATA_DIR = INFO_FLEX_DIR / "fullseason"
CHECK_DIR = INFO_FLEX_DIR / "fullseason_check"
WTP_CASES = dict(da.WTP_CASES)
CHECK_COLUMNS = ("gains_from_reallocation", "ag_opportunity_cost", "benefit_gain_from_agmax")


def _tag(hydrograph: str, label: str, wtp: float) -> str:
    return f"{POLICY}_{hydrograph}_{label}_{wtp:.2f}"


def baseline_check(hydrograph="medoid", label=da.CENTRAL_WTP_LABEL) -> None:
    """The unrestricted solve must reproduce the main model."""
    wtp = WTP_CASES[label]
    out = da.run_seasonal_simulation(
        WTP=wtp, policy=POLICY, hydrograph=hydrograph, wtp_label=label, output_dir=str(CHECK_DIR)
    )
    main = pd.read_csv(WTP_DIR / f"season_summary_{_tag(hydrograph, label, wtp)}.csv").iloc[0]
    new = out["summary"].iloc[0]
    worst = max(abs(float(main[c]) - float(new[c])) / max(1.0, abs(float(main[c]))) for c in CHECK_COLUMNS)
    if worst > 1e-6:
        raise RuntimeError(f"Fixed-share run does not match the main model (rel. diff {worst:.2e}).")
    print("Check passed: fixed-share run matches the main model.")


def _summarize(directory: Path, mode: str, hydrograph: str, label: str, wtp: float) -> dict:
    tag = _tag(hydrograph, label, wtp)
    s = pd.read_csv(directory / f"season_summary_{tag}.csv").iloc[0]
    wk = pd.read_csv(directory / f"season_weekly_{tag}.csv").set_index("week")
    columns = [f"actual_diversion_{z}" for z in ACTIVE_AG_NODES]
    agmax_tag = tag.replace(f"{POLICY}_", "agmax_", 1)
    agmax = pd.read_csv(WTP_DIR / f"season_weekly_{agmax_tag}.csv", usecols=["week", *columns]).set_index("week")
    agmax = agmax.loc[wk.index, columns]
    aug = agmax - wk[columns]
    row = {
        "mode": mode,
        "hydrograph": hydrograph,
        "wtp": label,
        "WTP": wtp,
        "gfr": float(s["gains_from_reallocation"]),
        "cost": float(s["ag_opportunity_cost"]),
        "delta_n": float(s["benefit_gain_from_agmax"]) / wtp,
        "aug_af": float(aug.to_numpy().sum()) * AF_PER_CFS_WEEK,
        "aug_af_before_start": float(aug.loc[wk.index < SHARE_START_WEEK].to_numpy().sum()) * AF_PER_CFS_WEEK,
        "status": s["solver_status"],
    }
    after = wk.index >= SHARE_START_WEEK
    for z in ACTIVE_AG_NODES:
        column = f"actual_diversion_{z}"
        baseline = agmax.loc[after, column]
        share = aug.loc[after, column] / baseline.where(baseline > 0)
        row[f"share_{z}"] = float(share.mean())
        row[f"share_spread_{z}"] = float(share.max() - share.min())
    return row


def _use_agmax_if_negative(out_dir: Path, hydrograph: str, label: str, wtp: float) -> None:
    """If the solved share has a negative exact gain, report Ag-max (zero share) instead."""
    tag = _tag(hydrograph, label, wtp)
    summary = out_dir / f"season_summary_{tag}.csv"
    if float(pd.read_csv(summary).iloc[0]["gains_from_reallocation"]) >= 0.0:
        return
    agmax_tag = tag.replace(f"{POLICY}_", "agmax_", 1)
    for kind in ("season_summary", "season_weekly", "season_reach"):
        src = pd.read_csv(WTP_DIR / f"{kind}_{agmax_tag}.csv")
        if "policy" in src.columns:
            src["policy"] = POLICY
        src.to_csv(out_dir / f"{kind}_{tag}.csv", index=False)
    print(f"{out_dir.name}/{tag}: negative exact gain; reporting zero share (Ag-max).")


def run_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    references = {
        hydrograph: build_agmax_context(hydrograph)["agmax_diversion_path"]
        for hydrograph in da.HYDROGRAPH_SCENARIOS
    }
    for label, wtp in WTP_CASES.items():
        for hydrograph in da.HYDROGRAPH_SCENARIOS:
            rows.append(_summarize(WTP_DIR, "weekly", hydrograph, label, wtp))
    for mode in MODES:
        out_dir = DATA_DIR / mode
        for hydrograph, reference in references.items():
            timing = CurtailmentTiming(mode, SHARE_START_WEEK, reference)
            for label, wtp in WTP_CASES.items():
                out = da.run_seasonal_simulation(
                    WTP=wtp, policy=POLICY, hydrograph=hydrograph, wtp_label=label,
                    output_dir=str(out_dir), curtailment=timing,
                )
                if not out["result"]["success"]:
                    print(f"WARNING: {mode}/{hydrograph}/{label}: {out['result']['message']}")
                _use_agmax_if_negative(out_dir, hydrograph, label, wtp)
                rows.append(_summarize(out_dir, mode, hydrograph, label, wtp))
    df = pd.DataFrame(rows)

    wide = df.pivot_table(index=["hydrograph", "wtp", "WTP"], columns="mode", values="gfr").reset_index()
    wide["value_before_start"] = wide["weekly"] - wide["weekly_after"]
    wide["value_of_weekly_targeting"] = wide["weekly_after"] - wide["fixed_share"]
    wide["fixed_share_pct_of_weekly"] = 100 * wide["fixed_share"] / wide["weekly"]
    wide = wide.sort_values(["hydrograph", "WTP"], ascending=[False, True])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_DIR / "fullseason_runs.csv", index=False)
    wide.to_csv(DATA_DIR / "fullseason_comparison.csv", index=False)
    print(f"\nStart week {SHARE_START_WEEK} (week containing June 1). Saved {DATA_DIR / 'fullseason_comparison.csv'}")
    return df, wide


def paired_results(results):
    keys = ["hydro", "WTP", "allocation"]
    weekly = results.loc[results.allocation.isin(INFORMATION_ORDER)]
    fixed = results.loc[results.allocation.str.endswith("_fixed_share")].copy()
    fixed["allocation"] = fixed.allocation.str.removesuffix("_fixed_share")
    comparison = fixed.merge(weekly, on=keys, suffixes=("_fixed", "_weekly"), validate="one_to_one")
    if len(comparison) != len(weekly):
        raise ValueError("Every weekly allocation must have a fixed-share comparison.")
    comparison["fixed_pct_of_own_weekly"] = 100 * comparison.welfare_fixed / comparison.welfare_weekly
    comparison["weekly_flexibility_value"] = comparison.welfare_weekly - comparison.welfare_fixed
    return comparison


def run():
    baseline_check()
    run_all()
    results, _ = compute_results(include_fixed_share=True)
    comparison = paired_results(results)
    data_dir = INFO_FLEX_DIR
    data_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(data_dir / "paired_comparison.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Only run the baseline check.")
    if parser.parse_args().check:
        baseline_check()
    else:
        run()
