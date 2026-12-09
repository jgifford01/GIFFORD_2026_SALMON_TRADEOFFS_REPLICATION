"""Gradient and Hessian of N* with respect to augmentation.

See Eqs. 13-14.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from model.network import RiverNetwork
from model.optimize import build_agmax_diversion_path, feasible_agmax_route, week_to_doy
from model.inflows import build_inflow_path, build_non_ag_withdrawal_path
from model.settings import BIOLOGICAL_WEEKS, DECISION_WEEKS

DEFAULT_ZONES = ("DI1", "DP", "DH")


DIVERSION_PARENT = {"DI1": "XI", "DP": "XP", "DH": "JW3-1"}


@dataclass(frozen=True)
class Direction:
    index: int
    label: str
    zone: str
    parent_node: str
    week: int
    doy: int


def hydrograph_label(drought: bool) -> str:
    return "drought" if bool(drought) else "medoid"


def build_directions(weeks: Iterable[int] = DECISION_WEEKS, zones: Iterable[str] = DEFAULT_ZONES) -> list[Direction]:
    directions = []
    for week in sorted(int(w) for w in weeks):
        for zone in zones:
            zone = str(zone)
            if zone not in DIVERSION_PARENT:
                raise ValueError(f"Unknown augmentation zone: {zone}")
            directions.append(
                Direction(
                    index=len(directions),
                    label=f"{zone}_w{week}",
                    zone=zone,
                    parent_node=DIVERSION_PARENT[zone],
                    week=week,
                    doy=int(week_to_doy(week)),
                )
            )
    return directions


def _copy_path(path: dict) -> dict:
    return {int(week): {str(node): float(value) for node, value in values.items()} for week, values in path.items()}


def build_agmax_context(hydrograph: str) -> dict:
    """Build the realized Ag-max allocation used as the derivative origin."""
    basin = RiverNetwork(hydrograph=hydrograph)
    inflow_path = build_inflow_path(hydrograph=hydrograph)
    requested_fixed = build_non_ag_withdrawal_path(basin, inflow_path)
    requested_diversion = build_agmax_diversion_path(basin, BIOLOGICAL_WEEKS, DECISION_WEEKS)
    requested_route = basin.route_season(
        inflow_path, diversion_path=requested_diversion, fixed_withdrawal_path=requested_fixed
    )
    route = feasible_agmax_route(
        basin, inflow_path, DECISION_WEEKS, requested_diversion, requested_route, fixed_withdrawal_path=requested_fixed
    )
    diversion_path = _copy_path(route["actual_diversion_path"])
    abundance = basin.valuation_model.evaluate_pooled_season(route["reach_flow_path"], basin.reach_lengths)
    return {
        "basin": basin,
        "inflow_path": inflow_path,
        "agmax_diversion_path": diversion_path,
        "agmax_fixed_withdrawal_path": requested_fixed,
        "route": route,
        "agmax_abundance": abundance["nstar"],
    }


def direction_reach_jacobians(basin: RiverNetwork, route: dict, directions: list[Direction]) -> dict[str, np.ndarray]:
    """Map reduced diversions to added flow below each diversion node."""
    route_weeks = [int(week) for week in route["weeks"]]
    week_index = {week: idx for idx, week in enumerate(route_weeks)}
    jacobians = {
        str(reach): np.zeros((len(route_weeks), len(directions)), dtype=float) for reach in route["reach_flow_path"]
    }
    for direction in directions:
        row = week_index[int(direction.week)]
        node = direction.zone
        while basin.G.out_degree(node):
            child = next(iter(basin.G.successors(node)))
            reach = basin.G[node][child].get("reach")
            if reach is not None:
                jacobians[str(reach)][row, int(direction.index)] = 1.0
            node = child
    return jacobians


def season_abundance_derivatives(basin: RiverNetwork, reach_flows: dict, include_hessian=True) -> dict:
    """Season abundance, gradient and Hessian over stacked (reach, week) flows.

    Capacity is pooled across reaches within each life stage and week (Eq. 7).
    """
    return basin.valuation_model.pooled_abundance_derivatives(reach_flows, basin.reach_lengths, include_hessian)


def stacked_jacobian(jacobians: dict, reaches: list) -> np.ndarray:
    """Direction-to-flow Jacobian with rows ordered (reach, week)."""
    return np.vstack([jacobians[reach] for reach in reaches])
