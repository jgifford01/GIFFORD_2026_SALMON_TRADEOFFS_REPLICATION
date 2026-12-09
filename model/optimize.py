"""Seasonal allocation problem and policies.

See Section 2.5 (Eqs. 23-29), Section 3.5 and Appendix A.1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence

import cvxpy as cp
import numpy as np

from model.ag_opportunity_cost import ACTIVE_AG_NODES, crop_cost_spec, node_opportunity_cost_details
from model.curtailment import CurtailmentTiming

FLOW_SCALE = 1_000.0
_FEASIBILITY_TOL = 1e-6
_CONSTANT_PRESSURE_REL_TOL = 1e-12
_MAX_ROUTE_RESIDUAL_CFS = 1e-3
_MAX_SCALED_BALANCE_RESIDUAL = 1e-6
_OPTIMAL_STATUSES = {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
# Light regularization keeps CLARABEL from stopping at "optimal_inaccurate"; W-max results are unchanged.
_DEFAULT_SOLVER_OPTIONS = {"static_regularization_constant": 1e-9}


@dataclass
class SeasonProblem:
    """CVXPY problem and the expressions needed to extract its solution."""

    problem: cp.Problem
    weeks: tuple[int, ...]
    decision_weeks: tuple[int, ...]
    diversion_nodes: tuple[str, ...]
    network_flow: cp.Variable
    diversion: cp.Variable
    balance_constraint: cp.Constraint
    constraints: list
    base_constraints: list
    abundance: cp.Expression
    benefit: cp.Expression
    agricultural_cost: cp.Expression
    upper_diversion: np.ndarray
    value_scale: float
    abundance_scale: float
    primary_dual_scale: float
    primary_dual_units: str
    habitat_diagnostics: Dict[str, dict]


def _total_abundance(season_eval: Mapping[str, object]) -> float:
    return float(season_eval["pooled"]["nstar"])


def _path_agricultural_cost(diversion_path: Mapping[int, Mapping[str, float]], decision_weeks: Sequence[int]) -> float:
    total = 0.0
    for week in decision_weeks:
        qd = diversion_path[int(week)]
        doy = week_to_doy(week)
        for node in ACTIVE_AG_NODES:
            details = node_opportunity_cost_details(node, qd.get(node, 0.0), doy)
            cost = float(details["minimized_cost"])
            if not np.isfinite(cost):
                raise ValueError(
                    f"Infeasible agricultural curtailment at week={week}, node={node}: "
                    f"diversion={float(qd.get(node, 0.0)):.12g}, "
                    f"minimum={float(details['minimum_diversion']):.12g}."
                )
            total += cost
    return float(total)


def _augmentation_from_routes(agmax_route, policy_route, weeks, diversion_nodes):
    """Measure policy-induced augmentation relative to realized Ag-max diversions."""
    baseline = agmax_route["actual_diversion_path"]
    realized = policy_route["actual_diversion_path"]
    return {
        week: {node: float(baseline[week].get(node, 0.0) - realized[week].get(node, 0.0)) for node in diversion_nodes}
        for week in weeks
    }


def _maximum_feasible_agricultural_cost(decision_weeks: Sequence[int]) -> float:
    """Crop cost of curtailing every diversion to its minimum feasible level."""
    total = 0.0
    for week in decision_weeks:
        doy = week_to_doy(week)
        for node in ACTIVE_AG_NODES:
            spec = crop_cost_spec(doy, node)
            details = node_opportunity_cost_details(node, float(spec["minimum_diversion"]), doy)
            total += float(details["minimized_cost"])
    return float(total)


def _minimum_diversion_path(
    agmax_diversion_path: Mapping[int, Mapping[str, float]],
    weeks: Sequence[int],
    decision_weeks: Sequence[int],
    diversion_nodes: Sequence[str],
) -> Dict[int, Dict[str, float]]:
    decision_set = set(int(w) for w in decision_weeks)
    path: Dict[int, Dict[str, float]] = {}
    for week in weeks:
        path[int(week)] = {}
        for node in diversion_nodes:
            agmax_diversion = float(agmax_diversion_path[int(week)].get(node, 0.0))
            if int(week) in decision_set and node in ACTIVE_AG_NODES:
                minimum = float(crop_cost_spec(week_to_doy(week), node)["minimum_diversion"])
                if agmax_diversion < minimum - _FEASIBILITY_TOL:
                    raise ValueError(
                        f"Ag-max diversion bound is below the minimum feasible agricultural "
                        f"diversion at week={week}, node={node}: {agmax_diversion} < {minimum}."
                    )
                path[int(week)][node] = minimum
            else:
                path[int(week)][node] = agmax_diversion
    return path


def _dense_paths(
    basin,
    weeks: Sequence[int],
    inflow_path: Mapping[int, Mapping[str, float]],
    extra_inflows_path: Optional[Mapping[int, Mapping[str, float]]],
    fixed_withdrawal_path: Optional[Mapping[int, Mapping[str, float]]],
) -> tuple[np.ndarray, np.ndarray]:
    spec = basin.flow_spec
    supply = np.zeros((len(spec.nodes), len(weeks)), dtype=float)
    fixed = np.zeros_like(supply)
    extra_inflows_path = extra_inflows_path or {}
    fixed_withdrawal_path = fixed_withdrawal_path or {}
    for column, week in enumerate(weeks):
        supply[:, column], fixed[:, column] = basin.weekly_balance_vectors(
            inflow_path[int(week)],
            extra_inflows=extra_inflows_path.get(int(week)),
            fixed_withdrawals=fixed_withdrawal_path.get(int(week)),
        )
    if np.any(~np.isfinite(supply)) or np.any(supply < 0.0):
        raise ValueError("Inflows and extra inflows must sum to finite nonnegative supplies.")
    if np.any(~np.isfinite(fixed)) or np.any(fixed < 0.0):
        raise ValueError("Fixed withdrawals must be finite and nonnegative.")
    return supply, fixed


def _upper_diversion_matrix(
    agmax_diversion_path: Mapping[int, Mapping[str, float]], weeks: Sequence[int], diversion_nodes: Sequence[str]
) -> np.ndarray:
    upper = np.asarray(
        [[float(agmax_diversion_path[int(week)].get(node, 0.0)) for week in weeks] for node in diversion_nodes],
        dtype=float,
    )
    if np.any(~np.isfinite(upper)) or np.any(upper < 0.0):
        raise ValueError("Ag-max diversion bounds must be finite and nonnegative.")
    return upper


def _pooled_habitat_expressions(basin, edge_flow: cp.Expression):
    """Basinwide pooled abundance (Eqs. 7-8, 12): one harmonic mean over pooled capacities."""
    network = basin.flow_spec
    valuation = basin.valuation_model
    lengths = {
        reach: length
        for reach, length in basin.reach_lengths.items()
        if length > 0.0 and reach in valuation.wua_files and reach in network.reach_to_edge
    }
    spec = valuation.pooled_pressure_spec(lengths)
    terms = spec["flow_dependent_terms"]
    if float(spec["replacement"]) <= 1.0 or not terms:
        raise ValueError("Pooled habitat model needs a viable, flow-dependent population.")

    by_reach: Dict[str, list] = {}
    for i, term in enumerate(terms):
        for comp in term["components"]:
            if comp["p"] <= 1.0 or comp["W_max"] <= 0.0 or comp["q_sat"] <= 0.0:
                raise ValueError(f"Invalid convex habitat coefficients for {comp['reach']}.")
            by_reach.setdefault(comp["reach"], []).append((i, term["week"], comp))

    constraints = []
    diagnostics: Dict[str, dict] = {}
    capacity_terms = [[] for _ in terms]
    for reach, items in by_reach.items():
        edge_idx = network.edge_index[network.reach_to_edge[reach]]
        weeks = np.asarray([week for _, week, _ in items], dtype=int)
        p = np.asarray([comp["p"] for _, _, comp in items], dtype=float)
        q_sat = np.asarray([comp["q_sat"] for _, _, comp in items], dtype=float)
        scale = np.asarray([comp["c"] * comp["W_max"] for _, _, comp in items], dtype=float)
        fraction = cp.Variable(len(items), nonneg=True, name=f"wua_fraction_{reach}")
        power = cp.Variable(len(items), nonneg=True, name=f"wua_power_{reach}")
        reach_flow = FLOW_SCALE * edge_flow[edge_idx, weeks]
        # WUA curve (Eq. 6) as a power cone, so habitat is concave in flow.
        constraints.extend(
            [
                fraction <= 1.0,
                fraction <= cp.multiply(1.0 / q_sat, reach_flow),
                power <= 1.0,
                cp.PowCone3D(power, np.ones(len(items)), 1.0 - fraction, alpha=1.0 / p),
            ]
        )
        for k, (i, _, _) in enumerate(items):
            capacity_terms[i].append(scale[k] * (1.0 - power[k]))
        diagnostics[reach] = {"n_flow_terms": len(items)}

    # Pooled capacity (Eq. 7) enters Theta (Eq. 8); N* (Eq. 12) is a harmonic mean.
    alpha = np.asarray([term["alpha"] for term in terms], dtype=float)
    max_y = np.asarray([sum(c["c"] * c["W_max"] for c in term["components"]) for term in terms]) / alpha
    y_scale = float(np.median(max_y))
    harmonic_inputs = [cp.sum(cp.hstack(capacity_terms[i])) / (alpha[i] * y_scale) for i in range(len(terms))]
    constant_pressure = float(spec["constant_pressure"])
    if constant_pressure > _CONSTANT_PRESSURE_REL_TOL * float(np.sum(1.0 / max_y)):
        harmonic_inputs.append(cp.Constant(1.0 / (constant_pressure * y_scale)))
    n_inputs = len(harmonic_inputs)
    abundance = float(spec["nstar_scale"]) * y_scale * cp.harmonic_mean(cp.hstack(harmonic_inputs)) / n_inputs
    for reach in diagnostics:
        diagnostics[reach]["y_scale"] = y_scale
    return abundance, constraints, diagnostics


def build_season_problem(
    basin,
    inflow_path,
    decision_weeks,
    policy_mode="wmax",
    agmax_diversion_path=None,
    extra_inflows_path=None,
    fixed_withdrawal_path=None,
    value_scale=1.0,
    abundance_scale=1.0,
    *,
    WTP=None,
    curtailment: CurtailmentTiming | None = None,
) -> SeasonProblem:
    """Construct the seasonal allocation problem at the given dollar value per fish."""
    policy = str(policy_mode).lower()
    if policy not in {"wmax", "nmax", "agmax"}:
        raise ValueError(f"Unknown policy_mode: {policy_mode}")
    if policy == "wmax" and WTP is None:
        raise ValueError("W-max requires a dollar value per fish (WTP).")
    WTP = float(WTP) if WTP is not None else 0.0
    if not np.isfinite(WTP) or WTP < 0.0:
        raise ValueError("WTP must be a finite, nonnegative value.")

    weeks = tuple(sorted(int(week) for week in inflow_path))
    expected_weeks = tuple(range(1, basin.valuation_model.N_WEEKS + 1))
    if weeks != expected_weeks:
        raise ValueError(
            "The habitat model requires inflow_path keys 1 through "
            f"{basin.valuation_model.N_WEEKS}; received {weeks}."
        )
    decision_weeks = tuple(sorted(int(week) for week in decision_weeks))
    if not set(decision_weeks).issubset(weeks):
        raise ValueError("decision_weeks must be contained in inflow_path")

    network = basin.flow_spec
    if agmax_diversion_path is None:
        decision_set = set(decision_weeks)
        agmax_diversion_path = {
            week: (
                basin.diversion_bounds(week_to_doy(week))
                if week in decision_set
                else {node: 0.0 for node in network.diversion_nodes}
            )
            for week in weeks
        }

    supply, fixed = _dense_paths(basin, weeks, inflow_path, extra_inflows_path, fixed_withdrawal_path)
    upper = _upper_diversion_matrix(agmax_diversion_path, weeks, network.diversion_nodes)
    value_scale = max(float(value_scale), 1.0)
    abundance_scale = max(float(abundance_scale), 1.0)

    network_flow = cp.Variable(
        (len(network.edges) + len(network.outlet_nodes), len(weeks)), nonneg=True, name="network_flow_scaled"
    )
    diversion = cp.Variable((len(network.diversion_nodes), len(weeks)), nonneg=True, name="diversion_scaled")

    # Node mass balance (Eq. 1) and diversion bounds (Eq. 2).
    balance = (
        network.balance_matrix @ network_flow
        + supply / FLOW_SCALE
        - fixed / FLOW_SCALE
        - network.diversion_selector @ diversion
        == 0.0
    )
    constraints = [balance, diversion <= upper / FLOW_SCALE]

    decision_set = set(decision_weeks)
    fixed_columns = [idx for idx, week in enumerate(weeks) if week not in decision_set]
    if fixed_columns:
        constraints.append(diversion[:, fixed_columns] == upper[:, fixed_columns] / FLOW_SCALE)

    # Agricultural opportunity cost: crop-level quadratic losses (Eqs. 17-20).
    agricultural_cost: cp.Expression = cp.Constant(0.0)
    crop_variables: Dict[tuple[int, str], cp.Variable] = {}
    week_index = {week: idx for idx, week in enumerate(weeks)}
    for week in decision_weeks:
        doy = week_to_doy(week)
        column = week_index[week]
        for node in ACTIVE_AG_NODES:
            crop = crop_cost_spec(doy, node)
            diversion_idx = network.diversion_index[node]
            diversion_cfs = FLOW_SCALE * diversion[diversion_idx, column]
            qbar = float(crop["qbar"])
            if upper[diversion_idx, column] > qbar + _FEASIBILITY_TOL:
                raise ValueError(f"Ag-max diversion exceeds agricultural qbar at week={week}, node={node}.")

            names = tuple(crop["crop_names"])
            if not names:
                constraints.append(diversion_cfs == qbar)
                continue

            augmentation = cp.Variable(len(names), nonneg=True, name=f"crop_augmentation_w{week}_{node}")
            caps = np.asarray(crop["caps"], dtype=float)
            betas = np.asarray(crop["betas"], dtype=float)
            constraints.extend([augmentation <= caps, cp.sum(augmentation) == qbar - diversion_cfs])
            agricultural_cost = agricultural_cost + cp.sum(cp.multiply(betas, cp.square(augmentation)))
            crop_variables[(week, node)] = augmentation

    edge_flow = network_flow[: len(network.edges), :]
    base_constraints = list(constraints)
    if policy == "agmax":
        abundance = cp.Constant(0.0)
        benefit = cp.Constant(0.0)
        habitat_constraints = []
        habitat_diagnostics = {}
    else:
        abundance, habitat_constraints, habitat_diagnostics = _pooled_habitat_expressions(basin, edge_flow)
        benefit = float(WTP) * abundance  # Eq. 15
        constraints.extend(habitat_constraints)
        if curtailment is not None:
            timing_constraints = curtailment.constraints(
                diversion, network.diversion_nodes, weeks, decision_weeks, FLOW_SCALE
            )
            constraints.extend(timing_constraints)
            base_constraints.extend(timing_constraints)

    # Policy objectives (Section 2.5): W-max, N-max, Ag-max.
    if policy == "wmax":
        objective = cp.Maximize((benefit - agricultural_cost) / value_scale)
        dual_scale = value_scale
        dual_units = "dollars_per_cfs_week"
    elif policy == "nmax":
        objective = cp.Maximize(abundance / abundance_scale)
        dual_scale = abundance_scale
        dual_units = "adult_equivalents_per_cfs_week"
    else:
        objective = cp.Minimize(agricultural_cost / value_scale)
        dual_scale = value_scale
        dual_units = "dollars_per_cfs_week"

    problem = cp.Problem(objective, constraints)
    if not problem.is_dcp():
        raise ValueError("The seasonal CVXPY problem failed disciplined-convex validation.")

    return SeasonProblem(
        problem=problem,
        weeks=weeks,
        decision_weeks=decision_weeks,
        diversion_nodes=network.diversion_nodes,
        network_flow=network_flow,
        diversion=diversion,
        balance_constraint=balance,
        constraints=constraints,
        base_constraints=base_constraints,
        abundance=abundance,
        benefit=benefit,
        agricultural_cost=agricultural_cost,
        upper_diversion=upper,
        value_scale=value_scale,
        abundance_scale=abundance_scale,
        primary_dual_scale=dual_scale,
        primary_dual_units=dual_units,
        habitat_diagnostics=habitat_diagnostics,
    )


def _solve(problem: cp.Problem, solver: str, solver_options: Optional[dict]) -> None:
    solver_name = str(solver).upper()
    if solver_name not in cp.installed_solvers():
        raise RuntimeError(
            f"CVXPY solver {solver_name!r} is not installed; installed solvers are " f"{cp.installed_solvers()}."
        )
    options = {**_DEFAULT_SOLVER_OPTIONS, **(solver_options or {})}
    problem.solve(solver=solver_name, warm_start=True, **options)
    if problem.status not in _OPTIMAL_STATUSES:
        raise RuntimeError(f"{solver_name} failed with status {problem.status!r}.")


def _extract_diversion_path(model: SeasonProblem) -> Dict[int, Dict[str, float]]:
    values = np.asarray(model.diversion.value, dtype=float) * FLOW_SCALE
    if values.shape != model.upper_diversion.shape or np.any(~np.isfinite(values)):
        raise RuntimeError("CVXPY returned invalid diversion values.")
    values = np.minimum(np.maximum(values, 0.0), model.upper_diversion)

    path: Dict[int, Dict[str, float]] = {}
    for column, week in enumerate(model.weeks):
        path[week] = {node: float(values[row, column]) for row, node in enumerate(model.diversion_nodes)}
    return path


def _route_residuals(basin, model: SeasonProblem, route: Mapping[str, object]) -> dict:
    cvx_network_flow = np.asarray(model.network_flow.value, dtype=float) * FLOW_SCALE
    network = basin.flow_spec
    routed_network_flow = np.zeros_like(cvx_network_flow)
    for column, week in enumerate(model.weeks):
        node_flows = route["node_flow_path"][week]
        for edge_idx, (tail, _head) in enumerate(network.edges):
            routed_network_flow[edge_idx, column] = float(node_flows[tail])
        for outlet_idx, node in enumerate(network.outlet_nodes):
            routed_network_flow[len(network.edges) + outlet_idx, column] = float(node_flows[node])

    balance_violation = np.asarray(model.balance_constraint.violation(), dtype=float)
    return {
        "max_route_flow_residual_cfs": float(np.max(np.abs(cvx_network_flow - routed_network_flow))),
        "max_scaled_balance_residual": float(np.max(np.abs(balance_violation))),
    }


def _extract_balance_duals(basin, model: SeasonProblem, raw_dual: np.ndarray) -> dict:
    # Node-balance multipliers lambda_it (Eqs. A11-A13).
    # Report the value of extra water as an objective improvement (a larger
    # maximand or a smaller minimized cost). Supply enters the equality with
    # coefficient +1/FLOW_SCALE, hence the leading minus sign.
    shadow = -np.asarray(raw_dual, dtype=float) * model.primary_dual_scale / FLOW_SCALE
    return {
        "units": model.primary_dual_units,
        "node_balance_path": {
            week: {node: float(shadow[row, column]) for row, node in enumerate(basin.flow_spec.nodes)}
            for column, week in enumerate(model.weeks)
        },
        "raw_scaled_equality_dual_path": {
            week: {node: float(raw_dual[row, column]) for row, node in enumerate(basin.flow_spec.nodes)}
            for column, week in enumerate(model.weeks)
        },
    }


# Conic solutions deliver withdrawals to solver tolerance, not exactly.
_BASELINE_SHORTFALL_TOL_CFS = 1e-4


def _senior_withdrawal_shortfall(route: Mapping[str, object], fixed_path) -> float:
    """Largest amount (cfs) by which a routed path shorts a fixed withdrawal."""
    worst = 0.0
    actual_path = route["actual_fixed_withdrawal_path"]
    for week, requested in (fixed_path or {}).items():
        actual = actual_path.get(week, {})
        for node, quantity in requested.items():
            worst = max(worst, float(quantity) - float(actual.get(node, 0.0)))
    return worst


def feasible_agmax_route(
    basin,
    inflow_path,
    decision_weeks,
    agmax_diversion_path,
    full_duty_route,
    extra_inflows_path=None,
    fixed_withdrawal_path=None,
    solver="CLARABEL",
    solver_options=None,
):
    """Ag-max baseline route that honors every senior fixed withdrawal."""
    if _senior_withdrawal_shortfall(full_duty_route, fixed_withdrawal_path) <= _FEASIBILITY_TOL:
        return full_duty_route
    baseline_model = build_season_problem(
        basin=basin,
        inflow_path=inflow_path,
        decision_weeks=decision_weeks,
        policy_mode="agmax",
        agmax_diversion_path=agmax_diversion_path,
        extra_inflows_path=extra_inflows_path,
        fixed_withdrawal_path=fixed_withdrawal_path,
        value_scale=max(1.0, abs(_maximum_feasible_agricultural_cost(decision_weeks))),
    )
    _solve(baseline_model.problem, solver, solver_options)
    route = basin.route_season(
        inflow_path,
        diversion_path=_extract_diversion_path(baseline_model),
        extra_inflows_path=extra_inflows_path or {},
        fixed_withdrawal_path=fixed_withdrawal_path or {},
    )
    remaining = _senior_withdrawal_shortfall(route, fixed_withdrawal_path)
    if remaining > _BASELINE_SHORTFALL_TOL_CFS:
        raise RuntimeError(
            "No allocation delivers all senior fixed withdrawals " f"(largest shortfall {remaining:.6g} cfs)."
        )
    return route


def solve_season_problem_cvxpy(
    basin,
    inflow_path,
    decision_weeks,
    policy_mode="wmax",
    agmax_diversion_path=None,
    extra_inflows_path=None,
    fixed_withdrawal_path=None,
    solver="CLARABEL",
    solver_options=None,
    nmax_flow_tolerance=1e-6,
    *,
    WTP,
    curtailment: CurtailmentTiming | None = None,
):
    """Solve the globally concave seasonal allocation problem (Eqs. 24, 26-28)."""
    policy = str(policy_mode).lower()
    weeks = tuple(sorted(int(week) for week in inflow_path))
    decision_weeks = tuple(sorted(int(week) for week in decision_weeks))
    if agmax_diversion_path is None:
        decision_set = set(decision_weeks)
        agmax_diversion_path = {
            week: (
                basin.diversion_bounds(week_to_doy(week))
                if week in decision_set
                else {node: 0.0 for node in basin.flow_spec.diversion_nodes}
            )
            for week in weeks
        }

    fixed_for_routing = fixed_withdrawal_path or {}
    extra_for_routing = extra_inflows_path or {}
    agmax_route = basin.route_season(
        inflow_path,
        diversion_path=agmax_diversion_path,
        extra_inflows_path=extra_for_routing,
        fixed_withdrawal_path=fixed_for_routing,
    )
    max_curtailment_cost = _maximum_feasible_agricultural_cost(decision_weeks)
    agmax_route = feasible_agmax_route(
        basin,
        inflow_path,
        decision_weeks,
        agmax_diversion_path,
        agmax_route,
        extra_inflows_path=extra_inflows_path,
        fixed_withdrawal_path=fixed_withdrawal_path,
        solver=solver,
        solver_options=solver_options,
    )
    agmax_eval = basin.evaluate_season(agmax_route["reach_flow_path"], WTP=WTP)
    agmax_benefit = float(agmax_eval["total_benefit"])
    agmax_abundance = _total_abundance(agmax_eval)
    agmax_ag_cost = _path_agricultural_cost(agmax_route["actual_diversion_path"], decision_weeks)

    minimum_path = _minimum_diversion_path(agmax_diversion_path, weeks, decision_weeks, basin.flow_spec.diversion_nodes)
    if curtailment is not None:
        curtailment.restrict_minimum_diversions(minimum_path, decision_weeks, basin.flow_spec.diversion_nodes)
    high_flow_route = basin.route_season(
        inflow_path,
        diversion_path=minimum_path,
        extra_inflows_path=extra_for_routing,
        fixed_withdrawal_path=fixed_for_routing,
    )
    high_flow_eval = basin.evaluate_season(high_flow_route["reach_flow_path"], WTP=WTP)
    high_flow_benefit = float(high_flow_eval["total_benefit"])
    high_flow_abundance = _total_abundance(high_flow_eval)

    value_scale = max(1.0, abs(agmax_benefit), abs(high_flow_benefit), abs(max_curtailment_cost))
    abundance_scale = max(1.0, abs(agmax_abundance), abs(high_flow_abundance))
    model = build_season_problem(
        basin=basin,
        inflow_path=inflow_path,
        decision_weeks=decision_weeks,
        policy_mode=policy,
        agmax_diversion_path=agmax_diversion_path,
        extra_inflows_path=extra_inflows_path,
        fixed_withdrawal_path=fixed_withdrawal_path,
        value_scale=value_scale,
        abundance_scale=abundance_scale,
        WTP=WTP,
        curtailment=curtailment,
    )

    _solve(model.problem, solver, solver_options)
    primary_status = model.problem.status
    primary_value = float(model.problem.value)
    primary_raw_dual = np.asarray(model.balance_constraint.dual_value, dtype=float).copy()
    primary_solve_time = float(model.problem.solver_stats.solve_time or 0.0)
    nmax_target = None
    nmax_flow_floor_count = 0
    secondary_status = None
    secondary_solve_time = 0.0

    if policy == "nmax":
        nmax_target = float(model.abundance.value)
        network = basin.flow_spec
        flow_floors: Dict[tuple[int, int], float] = {}
        for reach in model.habitat_diagnostics:
            edge_idx = network.edge_index[network.reach_to_edge[reach]]
            pressure = basin.valuation_model.reach_pressure_spec(reach)
            for term in pressure["flow_dependent_terms"]:
                column = int(term["week"])
                # Componentwise minimum feasible diversions produce the
                # greatest attainable flow on every edge of this converging
                # (non-branching) network.  Use that deterministic benchmark
                # rather than a tolerance-sensitive primary-solver flow.
                attained = min(float(high_flow_route["reach_flow_path"][reach][column]), float(term["q_sat"]))
                key = (edge_idx, column)
                flow_floors[key] = max(flow_floors.get(key, 0.0), attained)

        tolerance = max(float(nmax_flow_tolerance), 0.0)
        preservation_constraints = [
            FLOW_SCALE * model.network_flow[edge_idx, column] >= max(0.0, required_flow - tolerance)
            for (edge_idx, column), required_flow in sorted(flow_floors.items())
        ]
        nmax_flow_floor_count = len(preservation_constraints)
        secondary = cp.Problem(
            cp.Minimize(model.agricultural_cost / model.value_scale),
            [*model.base_constraints, *preservation_constraints],
        )
        if not secondary.is_dcp():
            raise ValueError("The N-max agricultural-loss tie-break is not DCP.")
        _solve(secondary, solver, solver_options)
        secondary_status = secondary.status
        secondary_solve_time = float(secondary.solver_stats.solve_time or 0.0)

    # Keep the direct conic solution for solver-to-router validation.  Agmax
    # may subsequently replace the reported path with its exact analytical
    # full-duty optimum, which should not contaminate that residual check.
    solver_diversion_path = _extract_diversion_path(model)
    optimal_diversion_path = solver_diversion_path
    agmax_full_duty_snap = False
    if policy == "agmax":
        # The Ag-max policy is the baseline itself: agmax_route diverts each
        # requested amount (every diversion's upper bound; loss falls as diversion
        # rises) or, where the river cannot supply it, all water available after
        # the senior withdrawals (feasible_agmax_route). Reporting that route
        # exactly avoids conic-tolerance curtailments.
        optimal_diversion_path = {
            week: {
                node: float(agmax_route["actual_diversion_path"][week].get(node, 0.0)) for node in model.diversion_nodes
            }
            for week in weeks
        }
        agmax_full_duty_snap = True
    solver_route = basin.route_season(
        inflow_path,
        diversion_path=solver_diversion_path,
        extra_inflows_path=extra_for_routing,
        fixed_withdrawal_path=fixed_for_routing,
    )
    optimal_route = basin.route_season(
        inflow_path,
        diversion_path=optimal_diversion_path,
        extra_inflows_path=extra_for_routing,
        fixed_withdrawal_path=fixed_for_routing,
    )
    optimal_eval = basin.evaluate_season(optimal_route["reach_flow_path"], WTP=WTP)
    benefit = float(optimal_eval["total_benefit"])
    abundance = _total_abundance(optimal_eval)
    candidate_ag_cost = _path_agricultural_cost(optimal_route["actual_diversion_path"], decision_weeks)
    ag_opportunity_cost = candidate_ag_cost - agmax_ag_cost
    gains_from_reallocation = (benefit - agmax_benefit) - ag_opportunity_cost  # SW = B - C

    if policy == "wmax":
        allocation_objective = benefit - ag_opportunity_cost
    elif policy == "nmax":
        allocation_objective = benefit
    elif policy == "agmax":
        allocation_objective = -ag_opportunity_cost
    else:
        raise ValueError(f"Unknown policy_mode: {policy_mode}")

    augmentations = _augmentation_from_routes(agmax_route, optimal_route, weeks, basin.flow_spec.diversion_nodes)

    crop_allocation_path: Dict[int, Dict[str, dict]] = {}
    for week in decision_weeks:
        doy = week_to_doy(week)
        crop_allocation_path[week] = {}
        for node in ACTIVE_AG_NODES:
            crop_allocation_path[week][node] = node_opportunity_cost_details(
                node, optimal_route["actual_diversion_path"][week].get(node, 0.0), doy
            )

    residuals = _route_residuals(basin, model, solver_route)
    residual_check_passed = (
        residuals["max_route_flow_residual_cfs"] <= _MAX_ROUTE_RESIDUAL_CFS
        and residuals["max_scaled_balance_residual"] <= _MAX_SCALED_BALANCE_RESIDUAL
    )
    duals = _extract_balance_duals(basin, model, primary_raw_dual)
    cvx_cost = float(model.agricultural_cost.value or 0.0)
    cvx_benefit = float(model.benefit.value or 0.0)
    status_text = str(primary_status)
    if secondary_status is not None:
        status_text += f"; nmax_tiebreak={secondary_status}"

    summary = {
        "policy": policy,
        "ag_model_spec": "convex_quadratic",
        "agmax_benefit": agmax_benefit,
        "benefit": benefit,
        "benefit_gain_from_agmax": benefit - agmax_benefit,
        "ag_opportunity_cost": ag_opportunity_cost,
        "gains_from_reallocation": gains_from_reallocation,
        "allocation_objective_value": allocation_objective,
    }
    diagnostics = {
        "solver": str(solver).upper(),
        "status": status_text,
        "is_dcp": bool(model.problem.is_dcp()),
        "primary_scaled_objective": primary_value,
        "primary_solve_time_seconds": primary_solve_time,
        "secondary_solve_time_seconds": secondary_solve_time,
        "value_scale": value_scale,
        "abundance_scale": abundance_scale,
        "cvxpy_benefit": cvx_benefit,
        "numeric_benefit": benefit,
        "cvxpy_agricultural_cost": cvx_cost,
        "numeric_agricultural_cost": candidate_ag_cost,
        "agmax_agricultural_cost": agmax_ag_cost,
        "numeric_abundance": abundance,
        "nmax_target_abundance": nmax_target,
        "nmax_flow_floor_count": nmax_flow_floor_count,
        "agmax_full_duty_snap": agmax_full_duty_snap,
        "residual_check_passed": residual_check_passed,
        **residuals,
        "habitat": model.habitat_diagnostics,
    }

    return {
        "summary": summary,
        "paths": {
            "agmax_diversion_path": agmax_diversion_path,
            "optimal_diversion_path": optimal_diversion_path,
            "actual_diversion_path": optimal_route["actual_diversion_path"],
            "fixed_withdrawal_path": fixed_withdrawal_path,
            "actual_fixed_withdrawal_path": optimal_route["actual_fixed_withdrawal_path"],
            "optimal_augmentation_path": augmentations,
            "reach_flow_path": optimal_route["reach_flow_path"],
            "node_flow_path": optimal_route["node_flow_path"],
            "crop_allocation_path": crop_allocation_path,
        },
        "agmax_season_eval": agmax_eval,
        "season_eval": optimal_eval,
        "duals": duals,
        "solver_diagnostics": diagnostics,
        "success": (
            primary_status in _OPTIMAL_STATUSES
            and (secondary_status is None or secondary_status in _OPTIMAL_STATUSES)
            and residual_check_passed
        ),
        "message": (
            f"{str(solver).upper()}: {status_text}" + ("; residual_check_failed" if not residual_check_passed else "")
        ),
    }


DIVERSION_ZONES = ("DI1", "DC", "DM", "DP", "DH")


def week_to_doy(week: int) -> int:
    """First day of year of model week ``week`` (week 1 starts January 1)."""
    return min(365, max(1, 1 + 7 * (int(week) - 1)))


def build_agmax_diversion_path(basin, biological_weeks, decision_weeks):
    """Return the Ag-max diversion path: full crop duty, capped at the district's
    recorded diversion for the network's hydrograph where that is lower (never below
    the minimum feasible diversion when some crops cannot be curtailed)."""
    decision_set = set(int(week) for week in decision_weeks)
    path = {}
    for week in biological_weeks:
        week = int(week)
        if week not in decision_set:
            path[week] = {zone: 0.0 for zone in DIVERSION_ZONES}
            continue
        doy = week_to_doy(week)
        bounds = dict(basin.diversion_bounds(doy))
        for node, cap in basin.agmax_crop_caps(week).items():
            minimum = float(crop_cost_spec(doy, node)["minimum_diversion"])
            bounds[node] = max(min(bounds[node], cap), minimum)
        path[week] = bounds
    return path


def solve_seasonal_allocation(
    basin,
    inflow_path,
    decision_weeks,
    policy_mode="wmax",
    agmax_diversion_path=None,
    extra_inflows_path=None,
    fixed_withdrawal_path=None,
    solver="CLARABEL",
    solver_options=None,
    nmax_flow_tolerance=1e-6,
    *,
    WTP,
    curtailment: CurtailmentTiming | None = None,
):
    """Solve one seasonal allocation under the requested paper policy."""
    if agmax_diversion_path is None:
        agmax_diversion_path = build_agmax_diversion_path(basin, sorted(inflow_path), decision_weeks)

    return solve_season_problem_cvxpy(
        basin=basin,
        inflow_path=inflow_path,
        decision_weeks=decision_weeks,
        policy_mode=policy_mode,
        agmax_diversion_path=agmax_diversion_path,
        extra_inflows_path=extra_inflows_path,
        fixed_withdrawal_path=fixed_withdrawal_path,
        solver=solver,
        solver_options=solver_options,
        nmax_flow_tolerance=nmax_flow_tolerance,
        WTP=WTP,
        curtailment=curtailment,
    )
