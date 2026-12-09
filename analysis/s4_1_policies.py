"""Solve Ag-max, N-max, MIFR and W-max for each hydrograph and WTP.

See Section 2.5 and Section 4.1. Writes results/allocations/.
"""

import os
from typing import Dict, Iterable

import cvxpy as cp
import pandas as pd

from model.settings import (  # noqa: F401  re-exported: other modules import these from here
    BIOLOGICAL_WEEKS,
    CENTRAL_WTP_LABEL,
    DECISION_WEEKS,
    HYDROGRAPH_SCENARIOS,
    WTP_CASES,
    WTP_DISPLAY_LABELS,
    WTP_ORDER,
    hydrograph_is_drought,
)
from model.inflows import build_inflow_path, build_non_ag_withdrawal_path  # re-exported
from model.network import RiverNetwork
from model.curtailment import CurtailmentTiming
from model.optimize import (
    FLOW_SCALE,
    _MAX_ROUTE_RESIDUAL_CFS,
    _MAX_SCALED_BALANCE_RESIDUAL,
    _OPTIMAL_STATUSES,
    _augmentation_from_routes,
    _extract_diversion_path,
    _maximum_feasible_agricultural_cost,
    _minimum_diversion_path,
    _path_agricultural_cost,
    _route_residuals,
    _total_abundance,
    week_to_doy,
    build_season_problem,
    feasible_agmax_route,
)
from model.optimize import DIVERSION_ZONES, build_agmax_diversion_path, solve_seasonal_allocation
from paths import WTP_DIR

OUTPUT_DIR = str(WTP_DIR)
POLICY_MODES = ("wmax", "nmax", "agmax", "mifr")


def _make_summary_row(result: dict, WTP: float, policy: str, hydrograph: str) -> pd.DataFrame:
    summary = result["summary"]
    diagnostics = result.get("solver_diagnostics", {})
    return pd.DataFrame(
        [
            {
                "hydrograph": hydrograph,
                "WTP": WTP,
                "policy": policy,
                "agmax_benefit": float(summary["agmax_benefit"]),
                "benefit": summary["benefit"],
                "benefit_gain_from_agmax": float(summary["benefit_gain_from_agmax"]),
                "ag_opportunity_cost": summary["ag_opportunity_cost"],
                "gains_from_reallocation": float(summary["gains_from_reallocation"]),
                "allocation_objective_value": float(summary["allocation_objective_value"]),
                "success": result["success"],
                "message": result["message"],
                "solver": diagnostics.get("solver", ""),
                "solver_status": diagnostics.get("status", ""),
                "is_dcp": diagnostics.get("is_dcp", False),
                "residual_check_passed": diagnostics.get("residual_check_passed", False),
                "solve_time_seconds": float(
                    diagnostics.get("primary_solve_time_seconds", 0.0)
                    + diagnostics.get("secondary_solve_time_seconds", 0.0)
                ),
                "max_route_flow_residual_cfs": diagnostics.get("max_route_flow_residual_cfs", float("nan")),
                "max_scaled_balance_residual": diagnostics.get("max_scaled_balance_residual", float("nan")),
            }
        ]
    )


def _make_weekly_df(
    inflow_path: Dict[int, Dict[str, float]],
    result: dict,
    biological_weeks: Iterable[int],
    decision_weeks: Iterable[int],
    hydrograph: str,
) -> pd.DataFrame:
    paths = result["paths"]
    decision_set = set(decision_weeks)
    weekly_rows = []

    for week in biological_weeks:
        row = {"week": int(week), "is_decision_week": int(week in decision_set), "hydrograph": hydrograph}

        for node, val in inflow_path[week].items():
            row[f"inflow_{node}"] = float(val)

        for zone in DIVERSION_ZONES:
            # The agmax_diversion column stores the requested cap.
            row[f"agmax_diversion_{zone}"] = float(paths["agmax_diversion_path"][week].get(zone, 0.0))
            row[f"optimal_diversion_{zone}"] = float(paths["optimal_diversion_path"][week].get(zone, 0.0))
            row[f"actual_diversion_{zone}"] = float(paths["actual_diversion_path"][week].get(zone, 0.0))
            row[f"augmentation_{zone}"] = float(paths["optimal_augmentation_path"][week].get(zone, 0.0))

        fixed_withdrawal_path = paths.get("fixed_withdrawal_path") or {}
        actual_fixed_withdrawal_path = paths.get("actual_fixed_withdrawal_path") or {}
        nodes = set(fixed_withdrawal_path.get(week, {})) | set(actual_fixed_withdrawal_path.get(week, {}))
        for node in sorted(nodes):
            row[f"fixed_withdrawal_{node}"] = float(fixed_withdrawal_path.get(week, {}).get(node, 0.0))
            row[f"actual_fixed_withdrawal_{node}"] = float(actual_fixed_withdrawal_path.get(week, {}).get(node, 0.0))

        for node, val in paths["node_flow_path"][week].items():
            row[f"node_flow_{node}"] = float(val)

        for reach, flows in paths["reach_flow_path"].items():
            row[f"reach_flow_{reach}"] = float(flows[week - 1])

        weekly_rows.append(row)

    return pd.DataFrame(weekly_rows)


def _make_reach_df(result: dict, hydrograph: str) -> pd.DataFrame:
    reach_rows = []
    agmax_reach_results = result["agmax_season_eval"].get("reach_results", {})

    for reach, out in result["season_eval"]["reach_results"].items():
        agmax_out = agmax_reach_results.get(reach, {})
        length_1000ft = float(out["length_1000ft"])
        row = {
            "reach": reach,
            "hydrograph": hydrograph,
            "length_1000ft": length_1000ft,
            "agmax_benefit_per_1000ft": float(agmax_out.get("benefit_per_1000ft", 0.0)),
            "benefit_per_1000ft": float(out["benefit_per_1000ft"]),
            "delta_benefit_per_1000ft": float(out["benefit_per_1000ft"] - agmax_out.get("benefit_per_1000ft", 0.0)),
            "agmax_benefit": float(agmax_out.get("benefit", 0.0)),
            "benefit": float(out["benefit"]),
            "delta_benefit": float(out["benefit"] - agmax_out.get("benefit", 0.0)),
        }

        species_keys = set(agmax_out.get("species_nstar_per_1000ft", {})) | set(out.get("species_nstar_per_1000ft", {}))
        agmax_total_nstar = 0.0
        total_nstar = 0.0
        for sp in sorted(species_keys):
            agmax_nstar = float(agmax_out.get("species_nstar_per_1000ft", {}).get(sp, 0.0))
            nstar = float(out.get("species_nstar_per_1000ft", {}).get(sp, 0.0))
            agmax_total_species_nstar = agmax_nstar * length_1000ft
            total_species_nstar = nstar * length_1000ft
            row[f"agmax_Nstar_per_1000ft_{sp}"] = agmax_nstar
            row[f"Nstar_per_1000ft_{sp}"] = nstar
            row[f"delta_Nstar_per_1000ft_{sp}"] = nstar - agmax_nstar
            row[f"agmax_total_Nstar_{sp}"] = agmax_total_species_nstar
            row[f"total_Nstar_{sp}"] = total_species_nstar
            row[f"delta_total_Nstar_{sp}"] = total_species_nstar - agmax_total_species_nstar
            agmax_total_nstar += agmax_total_species_nstar
            total_nstar += total_species_nstar

        row["agmax_total_Nstar"] = agmax_total_nstar
        row["total_Nstar"] = total_nstar
        row["delta_total_Nstar"] = total_nstar - agmax_total_nstar

        species_keys = set(agmax_out.get("species_benefit", {})) | set(out.get("species_benefit", {}))
        for sp in sorted(species_keys):
            agmax_benefit = float(agmax_out.get("species_benefit", {}).get(sp, 0.0))
            benefit = float(out.get("species_benefit", {}).get(sp, 0.0))
            row[f"agmax_benefit_{sp}"] = agmax_benefit
            row[f"benefit_{sp}"] = benefit
            row[f"delta_benefit_{sp}"] = benefit - agmax_benefit

        species_keys = set(agmax_out.get("species_benefit_per_1000ft", {})) | set(
            out.get("species_benefit_per_1000ft", {})
        )
        for sp in sorted(species_keys):
            agmax_benefit_per_1000ft = float(agmax_out.get("species_benefit_per_1000ft", {}).get(sp, 0.0))
            benefit_per_1000ft = float(out.get("species_benefit_per_1000ft", {}).get(sp, 0.0))
            row[f"agmax_benefit_per_1000ft_{sp}"] = agmax_benefit_per_1000ft
            row[f"benefit_per_1000ft_{sp}"] = benefit_per_1000ft
            row[f"delta_benefit_per_1000ft_{sp}"] = benefit_per_1000ft - agmax_benefit_per_1000ft

        reach_rows.append(row)

    return pd.DataFrame(reach_rows)


# MIFR policy
# Minimize agricultural opportunity cost subject to flow just below the Icicle,
# Peshastin and Highline diversions being at least min(MIFR, highest attainable flow) in
# every decision week. The highest attainable flow comes from curtailing every
# diversion to its minimum feasible level, which on this converging network
# maximizes flow on all edges at once. So the policy meets the MIFR at least cost
# where it can and gets as close as possible where it cannot. Like N-max, the
# allocation does not depend on WTP.

MIFR_NODES = ("DI1", "DP", "DH")  # Icicle, Peshastin and Highline (Wenatchee R. at Monitor)
MIFR_FLOOR_TOLERANCE_CFS = 1e-6  # floors sit this far below the target, as in N-max
# Light regularization: the default returns "optimal_inaccurate" for drought with
# the same cost to 1e-7, so this only cleans up the solver status.
MIFR_SOLVER_OPTIONS = {"max_iter": 500, "static_regularization_constant": 1e-9}


def mifr_floors(basin, inflow_path, agmax_diversion_path, fixed_withdrawal_path):
    """Weekly flow floor below each MIFR node: min(MIFR, highest attainable flow)."""
    weeks = sorted(inflow_path)
    high_flow = basin.route_season(
        inflow_path,
        diversion_path=_minimum_diversion_path(
            agmax_diversion_path, weeks, DECISION_WEEKS, basin.flow_spec.diversion_nodes
        ),
        fixed_withdrawal_path=fixed_withdrawal_path,
    )["node_flow_path"]
    return {
        (node, week): min(float(basin.mifr_bounds(week_to_doy(week))[node]), float(high_flow[week][node]))
        for week in DECISION_WEEKS
        for node in MIFR_NODES
    }


def solve_mifr_allocation(basin, inflow_path, agmax_diversion_path, fixed_withdrawal_path, solver="CLARABEL", *, WTP):
    """Least-cost MIFR allocation, in the format solve_seasonal_allocation returns."""
    network = basin.flow_spec
    floors = mifr_floors(basin, inflow_path, agmax_diversion_path, fixed_withdrawal_path)
    model = build_season_problem(
        basin=basin,
        inflow_path=inflow_path,
        decision_weeks=DECISION_WEEKS,
        policy_mode="agmax",  # objective = agricultural cost only; no habitat terms
        agmax_diversion_path=agmax_diversion_path,
        fixed_withdrawal_path=fixed_withdrawal_path,
        value_scale=max(1.0, _maximum_feasible_agricultural_cost(DECISION_WEEKS)),
    )
    # The flow leaving a node is the flow on the edge whose tail is that node.
    edge_from = {tail: idx for (tail, _head), idx in network.edge_index.items()}
    column = {week: idx for idx, week in enumerate(model.weeks)}
    floor_constraints = [
        FLOW_SCALE * model.network_flow[edge_from[node], column[week]] >= max(0.0, floor - MIFR_FLOOR_TOLERANCE_CFS)
        for (node, week), floor in sorted(floors.items())
    ]
    problem = cp.Problem(
        cp.Minimize(model.agricultural_cost / model.value_scale), [*model.constraints, *floor_constraints]
    )
    problem.solve(solver=solver, **MIFR_SOLVER_OPTIONS)
    if problem.status not in _OPTIMAL_STATUSES:
        raise RuntimeError(f"MIFR solve failed: {problem.status}")

    diversion_path = _extract_diversion_path(model)
    route = basin.route_season(inflow_path, diversion_path=diversion_path, fixed_withdrawal_path=fixed_withdrawal_path)
    residuals = _route_residuals(basin, model, route)
    shortfall = max(
        floor - MIFR_FLOOR_TOLERANCE_CFS - float(route["node_flow_path"][week][node])
        for (node, week), floor in floors.items()
    )
    if not (
        residuals["max_route_flow_residual_cfs"] <= _MAX_ROUTE_RESIDUAL_CFS
        and residuals["max_scaled_balance_residual"] <= _MAX_SCALED_BALANCE_RESIDUAL
        and shortfall <= _MAX_ROUTE_RESIDUAL_CFS
    ):
        raise RuntimeError(f"MIFR routing check failed: {residuals}, largest floor shortfall {shortfall:.3g} cfs.")

    agmax_route = feasible_agmax_route(
        basin,
        inflow_path,
        DECISION_WEEKS,
        agmax_diversion_path,
        basin.route_season(
            inflow_path, diversion_path=agmax_diversion_path, fixed_withdrawal_path=fixed_withdrawal_path
        ),
        fixed_withdrawal_path=fixed_withdrawal_path,
        solver=solver,
    )
    agmax_eval = basin.evaluate_season(agmax_route["reach_flow_path"], WTP=WTP)
    season_eval = basin.evaluate_season(route["reach_flow_path"], WTP=WTP)
    agmax_benefit = float(agmax_eval["total_benefit"])
    benefit = float(season_eval["total_benefit"])
    agmax_cost = _path_agricultural_cost(agmax_route["actual_diversion_path"], DECISION_WEEKS)
    cost = _path_agricultural_cost(route["actual_diversion_path"], DECISION_WEEKS)
    ag_opportunity_cost = cost - agmax_cost
    gfr = (benefit - agmax_benefit) - ag_opportunity_cost
    status = str(problem.status)

    return {
        "summary": {
            "agmax_benefit": agmax_benefit,
            "benefit": benefit,
            "benefit_gain_from_agmax": benefit - agmax_benefit,
            "ag_opportunity_cost": ag_opportunity_cost,
            "gains_from_reallocation": gfr,
            "allocation_objective_value": -ag_opportunity_cost,
        },
        "paths": {
            "agmax_diversion_path": agmax_diversion_path,
            "optimal_diversion_path": diversion_path,
            "actual_diversion_path": route["actual_diversion_path"],
            "fixed_withdrawal_path": fixed_withdrawal_path,
            "actual_fixed_withdrawal_path": route["actual_fixed_withdrawal_path"],
            "optimal_augmentation_path": _augmentation_from_routes(
                agmax_route, route, sorted(inflow_path), network.diversion_nodes
            ),
            "reach_flow_path": route["reach_flow_path"],
            "node_flow_path": route["node_flow_path"],
        },
        "agmax_season_eval": agmax_eval,
        "season_eval": season_eval,
        "success": True,
        "message": f"{solver}: {status}",
        "solver_diagnostics": {
            "solver": solver,
            "status": status,
            "is_dcp": True,
            "residual_check_passed": True,
            "primary_solve_time_seconds": float(problem.solver_stats.solve_time or 0.0),
            "numeric_abundance": _total_abundance(season_eval),
            **residuals,
        },
    }


def run_seasonal_simulation(
    WTP: float,
    policy: str = "wmax",
    hydrograph: str = "medoid",
    wtp_label: str = "custom",
    output_dir: str = OUTPUT_DIR,
    *,
    curtailment: CurtailmentTiming | None = None,
):
    policy = str(policy).lower()
    if policy not in POLICY_MODES:
        raise ValueError(f"Unknown policy {policy!r}; expected one of {POLICY_MODES}.")
    hydrograph = str(hydrograph).lower()
    hydrograph_is_drought(hydrograph)  # validates the name

    basin = RiverNetwork(hydrograph=hydrograph)
    inflow_path = build_inflow_path(hydrograph=hydrograph)
    fixed_withdrawal_path = build_non_ag_withdrawal_path(basin, inflow_path)
    agmax_diversion_path = build_agmax_diversion_path(basin, BIOLOGICAL_WEEKS, DECISION_WEEKS)

    if policy == "mifr":
        if curtailment is not None:
            raise ValueError("MIFR does not use a curtailment timing restriction.")
        result = solve_mifr_allocation(
            basin=basin,
            inflow_path=inflow_path,
            agmax_diversion_path=agmax_diversion_path,
            fixed_withdrawal_path=fixed_withdrawal_path,
            WTP=WTP,
        )
    else:
        result = solve_seasonal_allocation(
            basin=basin,
            inflow_path=inflow_path,
            decision_weeks=DECISION_WEEKS,
            policy_mode=policy,
            agmax_diversion_path=agmax_diversion_path,
            extra_inflows_path=None,
            fixed_withdrawal_path=fixed_withdrawal_path,
            solver="CLARABEL",
            WTP=WTP,
            curtailment=curtailment,
        )

    os.makedirs(output_dir, exist_ok=True)

    summary_df = _make_summary_row(result=result, WTP=WTP, policy=policy, hydrograph=hydrograph)
    weekly_df = _make_weekly_df(
        inflow_path=inflow_path,
        result=result,
        biological_weeks=BIOLOGICAL_WEEKS,
        decision_weeks=DECISION_WEEKS,
        hydrograph=hydrograph,
    )
    reach_df = _make_reach_df(result=result, hydrograph=hydrograph)

    tag = f"{policy}_{hydrograph}_{wtp_label}_{WTP:.2f}"

    summary_path = os.path.join(output_dir, f"season_summary_{tag}.csv")
    weekly_path = os.path.join(output_dir, f"season_weekly_{tag}.csv")
    reach_path = os.path.join(output_dir, f"season_reach_{tag}.csv")

    summary_df.to_csv(summary_path, index=False)
    weekly_df.to_csv(weekly_path, index=False)
    reach_df.to_csv(reach_path, index=False)

    print(f"Saved summary to: {summary_path}")
    print(f"Saved weekly paths to: {weekly_path}")
    print(f"Saved reach results to: {reach_path}")

    return {
        "summary": summary_df,
        "weekly": weekly_df,
        "reach": reach_df,
        "result": result,
        "paths": {"summary": summary_path, "weekly": weekly_path, "reach": reach_path},
    }


if __name__ == "__main__":
    outputs = {}
    for label, WTP in WTP_CASES.items():
        for hydrograph in HYDROGRAPH_SCENARIOS:
            for policy in POLICY_MODES:
                outputs[f"{policy}_{hydrograph}_{label}"] = run_seasonal_simulation(
                    WTP=WTP, policy=policy, hydrograph=hydrograph, wtp_label=label
                )
