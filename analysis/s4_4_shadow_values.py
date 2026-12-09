"""Diversion-node shadow values from W-max balance duals.

See Eqs. A11-A13 and Section 4.4.
"""

from __future__ import annotations

import os
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from analysis.s4_1_policies import (
    BIOLOGICAL_WEEKS,
    DECISION_WEEKS,
    WTP_CASES,
    build_inflow_path,
    build_non_ag_withdrawal_path,
    hydrograph_is_drought,
)
from model.network import RiverNetwork
from model.optimize import build_agmax_diversion_path, solve_seasonal_allocation, week_to_doy

DIVERSION_ZONES = ["DI1", "DP", "DH"]

from paths import SHADOW_DIR  # noqa: E402

OUTPUT_DIR = str(SHADOW_DIR)

# One direction per decision week (Figure 6).
DIRECTION_SCENARIOS = {
    "singleton_irrigation_weeks": {f"irrigation_week_{int(week)}": [int(week)] for week in DECISION_WEEKS},
}
DEFAULT_DIRECTION_SCENARIOS = ("singleton_irrigation_weeks",)
DUAL_ZERO_TOL = 1e-6


def _resolve_period_map(direction_scenario="singleton_irrigation_weeks", period_map=None):
    if period_map is not None:
        return period_map

    scenario = str(direction_scenario)
    if scenario not in DIRECTION_SCENARIOS:
        valid = ", ".join(sorted(DIRECTION_SCENARIOS))
        raise ValueError(f"Unknown direction_scenario '{scenario}'. Valid options: {valid}")
    return DIRECTION_SCENARIOS[scenario]


def _case_inputs(hydrograph: str):
    basin = RiverNetwork(hydrograph=hydrograph)
    inflow_path = build_inflow_path(hydrograph=hydrograph)
    fixed_withdrawal_path = build_non_ag_withdrawal_path(basin, inflow_path)
    agmax_diversion_path = build_agmax_diversion_path(basin, BIOLOGICAL_WEEKS, DECISION_WEEKS)
    return basin, inflow_path, fixed_withdrawal_path, agmax_diversion_path


def _solve_base_case(WTP: float, hydrograph: str, solver: str, solver_options: Optional[dict]):
    basin, inflow_path, fixed_withdrawal_path, agmax_diversion_path = _case_inputs(hydrograph)
    return solve_seasonal_allocation(
        basin=basin,
        inflow_path=inflow_path,
        decision_weeks=DECISION_WEEKS,
        policy_mode="wmax",
        WTP=WTP,
        agmax_diversion_path=agmax_diversion_path,
        extra_inflows_path=None,
        fixed_withdrawal_path=fixed_withdrawal_path,
        solver=solver,
        solver_options=solver_options,
    )


def _dual_row(*, base: Mapping[str, object], period_name: str, weeks, zone: str):
    """Return one directional derivative by aggregating node-balance duals."""
    duals = base.get("duals", {})
    dual_path = duals.get("node_balance_path", {})
    dual_units = str(duals.get("units", ""))

    weekly_duals = []
    missing = []
    for week in weeks:
        try:
            value = float(dual_path[int(week)][zone])
        except (KeyError, TypeError, ValueError):
            missing.append(int(week))
            continue
        if np.isfinite(value):
            # Additional water cannot lower this model's optimum because it
            # can always pass through the unbounded outlet.  Remove only
            # solver-scale sign noise around the theoretical zero bound.
            if -DUAL_ZERO_TOL <= value < 0.0:
                value = 0.0
            weekly_duals.append(value)
        else:
            missing.append(int(week))

    success = not missing and len(weekly_duals) == len(weeks)
    if success:
        derivative = float(np.sum(weekly_duals))
        normalized = derivative / len(weeks)
        message = "Aggregated CVXPY node-balance duals."
    else:
        derivative = np.nan
        normalized = np.nan
        message = f"Missing or nonfinite node-balance duals at diversion={zone}, " f"weeks={missing}."

    return {
        "period": str(period_name),
        "zone": zone,
        "node": zone,
        "success": bool(success),
        "message": message,
        "directional_derivative": derivative,
        "directional_derivative_mean_per_cfs_week": normalized,
        "derivative_source": "cvxpy_node_balance_dual",
        "dual_units": dual_units,
    }


def export_wmax_shadow_values(
    WTP,
    hydrograph="medoid",
    direction_scenario="singleton_irrigation_weeks",
    period_map=None,
    output_dir=OUTPUT_DIR,
    wtp_label="custom",
    solver="CLARABEL",
    solver_options=None,
    _base_result=None,
):
    """Write directional water values from one seasonal CVXPY solve."""
    period_map = _resolve_period_map(direction_scenario=direction_scenario, period_map=period_map)
    hydrograph = str(hydrograph).lower()
    hydrograph_is_drought(hydrograph)
    direction_scenario = str(direction_scenario)

    print(
        f"Starting W-max dual shadow-value run | WTP case={wtp_label} | "
        f"hydrograph={hydrograph} | scenario={direction_scenario} | "
        f"WTP={WTP:.2f}",
        flush=True,
    )

    if _base_result is None:
        print("Solving the seasonal CVXPY problem once...", flush=True)
        base = _solve_base_case(WTP=float(WTP), hydrograph=hydrograph, solver=solver, solver_options=solver_options)
    else:
        base = _base_result
        print("Reusing the seasonal CVXPY solve for this direction scenario...", flush=True)

    if not base["success"]:
        raise RuntimeError(f"W-max solve failed: {base['message']}")

    base_summary = base["summary"]
    base_paths = base["paths"]
    base_gfr = float(base_summary["gains_from_reallocation"])
    base_optimal_diversion_path = base_paths["optimal_diversion_path"]
    base_actual_diversion_path = base_paths["actual_diversion_path"]

    rows = []
    modeled_weeks = set(int(week) for week in BIOLOGICAL_WEEKS)
    for period_name, raw_weeks in period_map.items():
        weeks = sorted(int(week) for week in raw_weeks)
        if not weeks:
            continue
        unknown = sorted(set(weeks) - modeled_weeks)
        if unknown:
            raise ValueError(f"Period {period_name!r} contains weeks outside the modeled season: {unknown}")

        for zone in DIVERSION_ZONES:
            row = _dual_row(base=base, period_name=str(period_name), weeks=weeks, zone=zone)

            row.update(
                {
                    "hydrograph": hydrograph,
                    "WTP": float(WTP),
                    "policy": "wmax",
                    "direction_scenario": direction_scenario,
                    "n_weeks_in_direction": len(weeks),
                    "weeks": ",".join(str(week) for week in weeks),
                    "start_week": int(min(weeks)),
                    "end_week": int(max(weeks)),
                    "start_doy": int(week_to_doy(min(weeks))),
                    "end_doy": int(week_to_doy(max(weeks))),
                    "wmax_gfr": base_gfr,
                    "wmax_benefit": float(base_summary["benefit"]),
                    "wmax_ag_opportunity_cost": float(base_summary["ag_opportunity_cost"]),
                    "wmax_optimal_diversion_total": float(
                        sum(base_optimal_diversion_path[week].get(zone, 0.0) for week in weeks)
                    ),
                    "wmax_actual_diversion_total": float(
                        sum(base_actual_diversion_path[week].get(zone, 0.0) for week in weeks)
                    ),
                }
            )
            rows.append(row)

    if not rows:
        raise ValueError("The resolved period map contains no weeks.")

    df = pd.DataFrame(rows).sort_values(["period", "zone"]).reset_index(drop=True)

    os.makedirs(output_dir, exist_ok=True)
    tag = f"{wtp_label}_{hydrograph}_{direction_scenario}_wmax_{WTP:.2f}"
    outpath = os.path.join(output_dir, f"shadow_values_{tag}.csv")
    df.to_csv(outpath, index=False)

    print(f"Saved {len(df)} dual-based shadow values to: {outpath}", flush=True)

    return {"shadow_values_df": df, "base_result": base, "path": outpath}


def run_all_wmax_shadow_values(
    hydrographs=("medoid", "drought"),
    direction_scenarios=DEFAULT_DIRECTION_SCENARIOS,
    output_dir=OUTPUT_DIR,
    solver="CLARABEL",
    solver_options=None,
):
    """Run each WTP--hydrograph case once and reuse its W-max duals."""
    outputs = {}
    if isinstance(direction_scenarios, str):
        direction_scenarios = (direction_scenarios,)

    for label, WTP in WTP_CASES.items():
        for hydrograph in hydrographs:
            shared_base_result = None
            for direction_scenario in direction_scenarios:
                key = f"{label}_{hydrograph}_{direction_scenario}"
                output = export_wmax_shadow_values(
                    WTP=WTP,
                    hydrograph=hydrograph,
                    direction_scenario=direction_scenario,
                    output_dir=output_dir,
                    wtp_label=label,
                    solver=solver,
                    solver_options=solver_options,
                    _base_result=shared_base_result,
                )
                shared_base_result = output["base_result"]
                outputs[key] = output

    return outputs


if __name__ == "__main__":
    outputs = run_all_wmax_shadow_values(
        hydrographs=("medoid", "drought"), direction_scenarios=DEFAULT_DIRECTION_SCENARIOS, output_dir=OUTPUT_DIR
    )

    for key, out in outputs.items():
        print(f"{key}: {out['path']}", flush=True)
        print(out["shadow_values_df"].head(), flush=True)
