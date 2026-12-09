"""Marginal benefit and cost surfaces for Figure 4.

See Section 4.2.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from model.ag_opportunity_cost import diversion_bound_lookup_dict, node_opportunity_cost_details
from model.derivatives import (
    DEFAULT_ZONES,
    build_agmax_context,
    build_directions,
    direction_reach_jacobians,
    hydrograph_label,
    season_abundance_derivatives,
    stacked_jacobian,
)
from model.settings import DECISION_WEEKS
from paths import DIAGNOSTICS

SUPPLY_DATES = (
    "2025-05-01",
    "2025-05-08",
    "2025-05-15",
    "2025-05-23",
    "2025-06-01",
    "2025-06-08",
    "2025-06-15",
    "2025-06-23",
    "2025-07-01",
    "2025-07-08",
    "2025-07-15",
    "2025-07-23",
    "2025-08-01",
    "2025-08-08",
    "2025-08-15",
    "2025-08-23",
    "2025-09-01",
    "2025-09-08",
    "2025-09-15",
    "2025-09-23",
    "2025-10-01",
    "2025-10-08",
    "2025-10-15",
)


SUPPLY_DERIVATIVE_METHOD = "analytic_quadratic_active_set"


def value_measure(WTP: float, wtp_label: str) -> str:
    if str(wtp_label).lower() == "abundance" or np.isclose(float(WTP), 1.0):
        return "abundance"
    return "benefit"


def build_volume_grid(volume_max: float, volume_step: float) -> np.ndarray:
    if volume_max < 0.0 or volume_step <= 0.0:
        raise ValueError("Volume maximum must be nonnegative and step positive.")
    grid = np.arange(0.0, volume_max + 0.5 * volume_step, volume_step)
    grid = grid[grid <= volume_max + 1e-10]
    if grid.size == 0 or not np.isclose(grid[0], 0.0):
        grid = np.insert(grid, 0, 0.0)
    if not np.isclose(grid[-1], volume_max):
        grid = np.append(grid, volume_max)
    return np.unique(np.round(grid, 10))


def estimate_partial_surface(
    WTP: float = 1.0,
    wtp_label: str = "abundance",
    drought: bool = False,
    weeks: Iterable[int] = DECISION_WEEKS,
    zones: Iterable[str] = DEFAULT_ZONES,
    volume_max: float = 500.0,
    volume_step: float = 1.0,
    stop_at_zero: bool = False,
    marginal_tolerance: float = 1e-6,
) -> pd.DataFrame:
    """Return analytical first partials over augmentation-volume rays."""
    directions = build_directions(weeks, zones)
    if not directions:
        raise ValueError("No augmentation directions were requested.")
    WTP = float(WTP)
    if not np.isfinite(WTP) or WTP < 0.0:
        raise ValueError("WTP must be a finite, nonnegative value.")
    context = build_agmax_context(hydrograph_label(drought))
    agmax_benefit = WTP * context["agmax_abundance"]
    basin = context["basin"]
    route = context["route"]
    base_flows = {str(reach): np.asarray(flows, dtype=float) for reach, flows in route["reach_flow_path"].items()}
    jacobians = direction_reach_jacobians(basin, route, directions)
    volumes = build_volume_grid(float(volume_max), float(volume_step))
    measure = value_measure(WTP, wtp_label)
    units = "abundance_per_cfs_week" if measure == "abundance" else "dollars_per_cfs_week"
    base = season_abundance_derivatives(basin, base_flows, include_hessian=False)
    reaches = base["reaches"]
    method = base["derivative_method"]
    J = stacked_jacobian(jacobians, reaches)
    n_weeks = basin.valuation_model.N_WEEKS
    vm = basin.valuation_model
    frames = []

    for direction in directions:
        delta = J[:, direction.index]
        deltas = {reach: delta[k * n_weeks : (k + 1) * n_weeks] for k, reach in enumerate(reaches)}
        affected = sorted(r for r, d in deltas.items() if np.any(d))
        # Every volume level on the ray in one analytic evaluation.
        abundance, abundance_slopes = vm.pooled_directional_derivatives(
            base_flows, deltas, volumes, basin.reach_lengths
        )
        benefits, partials = WTP * abundance, WTP * abundance_slopes

        n_keep = len(volumes)
        stop_reason = "volume_cap"
        if stop_at_zero:
            hits = np.flatnonzero((volumes > 0.0) & (partials <= marginal_tolerance))
            if hits.size:
                n_keep = int(hits[0]) + 1
                stop_reason = "marginal_zero"
        week = int(direction.week)
        frames.append(
            pd.DataFrame(
                {
                    "label": direction.label,
                    "zone": direction.zone,
                    "parent_node": direction.parent_node,
                    "week": week,
                    "doy": int(direction.doy),
                    "date": (pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(direction.doy) - 1)).strftime(
                        "%Y-%m-%d"
                    ),
                    "augmentation": volumes[:n_keep],
                    "benefit": benefits[:n_keep],
                    "delta_benefit": benefits[:n_keep] - agmax_benefit,
                    "partial_derivative": partials[:n_keep],
                    "agmax_benefit": agmax_benefit,
                    "agmax_parent_flow": float(route["node_flow_path"][week].get(direction.parent_node, np.nan)),
                    "agmax_zone_flow": float(route["node_flow_path"][week].get(direction.zone, np.nan)),
                    "affected_reaches": ";".join(affected),
                    "stop_augmentation": float(volumes[n_keep - 1]),
                    "stop_reason": stop_reason,
                    "terminal_partial_derivative": float(partials[n_keep - 1]),
                    "value_measure": measure,
                    "partial_units": units,
                    "WTP": float(WTP),
                    "wtp_label": str(wtp_label),
                    "hydrograph": hydrograph_label(drought),
                    "is_drought": bool(drought),
                    "allocation_reference": "agmax_actual",
                    "fixed_withdrawal_mode": "actual",
                    "derivative_method": method,
                    "marginal_tolerance": float(marginal_tolerance),
                }
            )
        )
    return pd.concat(frames, ignore_index=True).sort_values(["week", "zone", "augmentation"]).reset_index(drop=True)


def save_partial_surface(surface: pd.DataFrame, output_dir=DIAGNOSTICS / "partial") -> Path:
    """Optionally export one plot-ready analytical first-partial surface."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hydrograph = str(surface["hydrograph"].iloc[0])
    wtp_label = str(surface["wtp_label"].iloc[0])
    volume_max = float(surface["augmentation"].max())
    unique_volumes = np.sort(surface["augmentation"].unique())
    volume_step = float(np.diff(unique_volumes)[0]) if len(unique_volumes) > 1 else 0.0
    tag_max = f"{volume_max:g}".replace(".", "p")
    tag_step = f"{volume_step:g}".replace(".", "p")
    path = output_dir / (
        f"partial_surface_by_zone_{wtp_label}_{hydrograph}_agmax_" f"vol0_{tag_max}_step{tag_step}.csv"
    )
    surface.to_csv(path, index=False)
    return path


def _date_to_doy(date_str: str) -> int:
    return datetime.strptime(str(date_str), "%Y-%m-%d").timetuple().tm_yday


def augmentation_grid(max_augmentation: float, step: float) -> np.ndarray:
    if not np.isfinite(max_augmentation) or max_augmentation <= 0.0:
        return np.asarray([0.0], dtype=float)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("Grid step must be a positive finite number.")
    grid = np.arange(0.0, max_augmentation + 0.5 * step, step)
    grid = grid[grid <= max_augmentation + 1e-10]
    if grid[-1] < max_augmentation - 1e-10:
        grid = np.append(grid, max_augmentation)
    return np.unique(np.round(grid, 10))


def build_agricultural_supply_surface(
    dates: Iterable[str] = SUPPLY_DATES, zones: Iterable[str] = DEFAULT_ZONES, grid_step: float = 0.05
) -> pd.DataFrame:
    """Return exact crop-active-set marginal costs on a plotting grid."""
    rows = []
    for date_str in dates:
        doy = _date_to_doy(date_str)
        bounds = diversion_bound_lookup_dict(doy)
        for node in zones:
            qbar = float(bounds.get(node, 0.0))
            if qbar <= 0.0:
                continue
            zero = node_opportunity_cost_details(node, qbar, doy)
            cap = min(qbar, float(zero.get("total_cap", 0.0)))
            if cap <= 0.0:
                continue
            for augmentation in augmentation_grid(cap, grid_step):
                q_remaining = max(qbar - float(augmentation), 0.0)
                detail = node_opportunity_cost_details(node, q_remaining, doy)
                rows.append(
                    {
                        "date": str(date_str),
                        "doy": int(doy),
                        "zone": str(node),
                        "qbar": qbar,
                        "augmentation_released": float(augmentation),
                        "q_remaining": q_remaining,
                        "total_cost": float(detail["minimized_cost"]),
                        "supply_cost": float(detail["marginal_cost"]),
                        "lookup_total_cap": float(zero.get("total_cap", 0.0)),
                        "max_augmentation": cap,
                        "derivative_method": SUPPLY_DERIVATIVE_METHOD,
                    }
                )
    return pd.DataFrame(rows)
