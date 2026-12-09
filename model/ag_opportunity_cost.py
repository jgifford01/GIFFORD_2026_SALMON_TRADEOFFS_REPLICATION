"""Crop opportunity costs of curtailment.

See Section 2.4 (Eqs. 17-22), Section 3.4 and Eq. A18.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


from paths import INPUTS as _LOOKUP_DIR  # noqa: E402

_TOL = 1e-10

_IRR = pd.read_csv(_LOOKUP_DIR / "irr_demand.csv")
_IRR["DATE"] = pd.to_datetime(_IRR["DATE"], format="%d-%b")
_IRR["DOY"] = _IRR["DATE"].dt.dayofyear
_IRR = _IRR.sort_values("DOY").reset_index(drop=True)


def _read_cost_lookup(path) -> pd.DataFrame:
    table = pd.read_csv(path)
    table["DATE"] = pd.to_datetime(table["DATE"], format="%d-%b")
    table["DOY"] = table["DATE"].dt.dayofyear
    return table.sort_values("DOY").reset_index(drop=True)


DEFAULT_COST_LOOKUP = _LOOKUP_DIR / "ac_lookup.csv"
_AC = _read_cost_lookup(DEFAULT_COST_LOOKUP)

_DUTY = pd.read_csv(_LOOKUP_DIR / "crop_duty.csv")
_DUTY["DATE"] = pd.to_datetime(_DUTY["DATE"], format="%d-%b")
_DUTY["DOY"] = _DUTY["DATE"].dt.dayofyear
_DUTY = _DUTY.sort_values("DOY").reset_index(drop=True)



def use_cost_lookup(path=DEFAULT_COST_LOOKUP) -> None:
    """Price curtailment with another weekly cost table (same layout as ac_lookup.csv).

    Used by sensitivity runs; call again with no argument to restore the default.
    """
    global _AC
    _AC = _read_cost_lookup(path)

ACTIVE_AG_NODES = ("DI1", "DP", "DH")
CROP_NAMES = ("PEAR", "APPLE", "CHERRY", "ALFALFA")

NODE_CROP_SHARES = {
    "DI1": {"PEAR": 0.892, "APPLE": 0.058, "CHERRY": 0.035, "ALFALFA": 0.015},
    "DP": {"PEAR": 0.875, "APPLE": 0.040, "CHERRY": 0.043, "ALFALFA": 0.042},
    "DH": {"PEAR": 0.476, "APPLE": 0.124, "CHERRY": 0.313, "ALFALFA": 0.087},
}

# Irrigated acreage served by each diversion (Table 3).
NODE_ACRES = {"DI1": 3467.0, "DP": 1918.0, "DH": 2104.0}
_FRUIT_DUTY_COLUMNS = {"PEAR": "PEAR", "APPLE": "APPLE", "CHERRY": "CHERRY"}

_IRRIGATION_COLUMNS = {"DI1": "Icicle", "DP": "Peshastin", "DH": "Highline"}
_AC_COLUMNS = {"PEAR": "PEAR", "APPLE": "APPLE", "CHERRY": "CHERRY", "ALFALFA": "ALF_GH"}


def week_mean(table: pd.DataFrame, t: int, columns) -> pd.Series:
    """Mean over the week starting on day ``t`` of the row in force each day (rows dated by DOY)."""
    days = np.arange(int(t), int(t) + 7)
    rows = table.iloc[np.clip(np.searchsorted(table["DOY"], days, side="right") - 1, 0, None)]
    return rows[list(columns)].astype(float).mean(skipna=False)


def model_node(node: str) -> str:
    """Return the model node name for a diversion label (``DI`` -> ``DI1``)."""
    return "DI1" if str(node) == "DI" else str(node)


def _area_duty(t: int, node: str) -> float:
    """Area-total duty from the AgWeatherNet schedule (irr_demand.csv), in cfs."""
    return float(week_mean(_IRR, t, [_IRRIGATION_COLUMNS[node]]).iloc[0])


def crop_duty_lookup(t: int, node: str) -> Dict[str, float]:
    """Full-duty diversion of each crop at a node (cfs)."""
    node = model_node(node)
    if node not in ACTIVE_AG_NODES:
        return {}
    area_per_acre = _area_duty(t, node) / NODE_ACRES[node]
    row = week_mean(_DUTY, t, _FRUIT_DUTY_COLUMNS.values())
    duties = {}
    for crop in CROP_NAMES:
        acres = NODE_CROP_SHARES[node][crop] * NODE_ACRES[node]
        per_acre = float(row[_FRUIT_DUTY_COLUMNS[crop]]) if crop in _FRUIT_DUTY_COLUMNS else np.nan
        duties[crop] = acres * (per_acre if np.isfinite(per_acre) else area_per_acre)
    return duties


def diversion_bound_lookup(t: int) -> Tuple[float, float, float]:
    """Return ``(Highline, Icicle, Peshastin)`` full-duty diversions (sum of crop duties)."""
    return tuple(float(sum(crop_duty_lookup(t, node).values())) for node in ("DH", "DI1", "DP"))


def diversion_bound_lookup_dict(t: int) -> Dict[str, float]:
    highline, icicle, peshastin = diversion_bound_lookup(t)
    return {"DI1": icicle, "DC": 0.0, "DM": 0.0, "DP": peshastin, "DH": highline}


def average_cost_lookup_dict(t: int) -> Dict[str, float]:
    """Return crop average costs; missing values remain ``nan``."""
    row = week_mean(_AC, t, _AC_COLUMNS.values())
    return {crop: float(row[column]) for crop, column in _AC_COLUMNS.items()}


def crop_cost_spec(t: int, node: str) -> Dict[str, object]:
    """Return the exact convex crop-cost specification for one node/date."""
    node = model_node(node)
    if node not in ACTIVE_AG_NODES:
        return {
            "node": node,
            "doy": int(t),
            "qbar": 0.0,
            "crop_names": tuple(),
            "betas": np.zeros(0, dtype=float),
            "caps": np.zeros(0, dtype=float),
            "total_augmentable": 0.0,
            "total_cap": 0.0,
            "minimum_diversion": 0.0,
            "unavailable_crops": tuple(),
            "crop_duties": {},
            "average_costs": {},
        }

    duties = crop_duty_lookup(t, node)
    qbar = float(sum(duties.values()))
    costs = average_cost_lookup_dict(t)
    available_names = tuple(crop for crop in CROP_NAMES if np.isfinite(costs[crop]) and duties[crop] > _TOL)
    unavailable_names = tuple(crop for crop in CROP_NAMES if crop not in available_names)
    caps = np.asarray([duties[crop] for crop in available_names], dtype=float)
    betas = np.asarray([costs[crop] / duties[crop] for crop in available_names], dtype=float)
    total_augmentable = float(np.sum(caps))
    minimum_diversion = max(0.0, qbar - total_augmentable)
    if minimum_diversion <= _TOL * max(1.0, qbar):
        minimum_diversion = 0.0

    if np.any(~np.isfinite(betas)) or np.any(betas <= 0.0):
        raise ValueError(f"Invalid active-crop beta for node={node}, doy={int(t)}")

    return {
        "node": node,
        "doy": int(t),
        "qbar": qbar,
        "crop_names": available_names,
        "betas": betas,
        "caps": caps,
        "total_augmentable": total_augmentable,
        "total_cap": total_augmentable,
        "minimum_diversion": minimum_diversion,
        "unavailable_crops": unavailable_names,
        "crop_duties": duties,
        "average_costs": costs,
    }


def _validate_crop_arrays(
    betas: Sequence[float], caps: Sequence[float], crop_names: Optional[Sequence[str]]
) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
    betas_array = np.asarray(betas, dtype=float).reshape(-1)
    caps_array = np.asarray(caps, dtype=float).reshape(-1)
    if betas_array.size != caps_array.size:
        raise ValueError("betas and caps must have the same length")

    if crop_names is None:
        names = tuple(f"crop_{i}" for i in range(betas_array.size))
    else:
        names = tuple(str(name) for name in crop_names)
        if len(names) != betas_array.size:
            raise ValueError("crop_names must have the same length as betas and caps")

    if np.any(~np.isfinite(betas_array)) or np.any(betas_array <= 0.0):
        raise ValueError("betas must be finite and strictly positive")
    if np.any(~np.isfinite(caps_array)) or np.any(caps_array < 0.0):
        raise ValueError("caps must be finite and non-negative")

    keep = caps_array > _TOL
    return (betas_array[keep], caps_array[keep], tuple(name for name, use in zip(names, keep) if use))


def solve_crop_allocation(
    total_augmentation: float, betas: Sequence[float], caps: Sequence[float], crop_names: Optional[Sequence[str]] = None
) -> Dict[str, object]:
    """Solve the bounded separable quadratic crop allocation exactly (Eq. 20)."""
    betas_array, caps_array, names = _validate_crop_arrays(betas, caps, crop_names)
    requested = max(float(total_augmentation), 0.0)
    total_cap = float(np.sum(caps_array))
    if requested > total_cap + _TOL:
        raise ValueError(f"augmentation {requested:.12g} exceeds available crop capacity {total_cap:.12g}")

    target = min(requested, total_cap)
    allocation = np.zeros_like(caps_array)
    free = np.ones(caps_array.size, dtype=bool)
    remaining = target

    # Equal marginal cost across uncapped crops; capped crops drop out (Eq. 20).
    while remaining > _TOL and np.any(free):
        inv_beta = 1.0 / betas_array[free]
        trial_free = remaining * inv_beta / float(np.sum(inv_beta))
        trial = np.zeros_like(allocation)
        trial[free] = trial_free
        hits = free & (trial >= caps_array - _TOL)

        if not np.any(hits):
            allocation[free] = trial[free]
            remaining = 0.0
            break

        allocation[hits] = caps_array[hits]
        free[hits] = False
        remaining = max(0.0, target - float(np.sum(allocation)))

    # Numerical cleanup at the all-caps boundary.
    allocation = np.minimum(np.maximum(allocation, 0.0), caps_array)
    allocated = float(np.sum(allocation))
    if abs(allocated - target) > 1e-8 * max(1.0, target):
        raise RuntimeError("crop active-set allocation failed to meet its balance")

    positive = allocation > _TOL
    exhausted = allocation >= caps_array - _TOL
    interior = positive & ~exhausted
    cost = float(np.sum(betas_array * np.square(allocation)))  # zone cost, Eq. 20

    if target <= _TOL or allocation.size == 0:
        marginal_cost = 0.0
    elif np.any(interior):
        marginal_cost = float(np.mean(2.0 * betas_array[interior] * allocation[interior]))
    else:
        # At total capacity this is the left derivative of the value function.
        marginal_cost = float(np.max(2.0 * betas_array * allocation))

    remaining_crops = ~exhausted
    aggregate_beta = 1.0 / float(np.sum(1.0 / betas_array[remaining_crops])) if np.any(remaining_crops) else 0.0

    return {
        "total_augmentation": requested,
        "feasible_augmentation": target,
        "infeasible_excess": 0.0,
        "feasible": True,
        "allocation": {name: float(value) for name, value in zip(names, allocation)},
        "active_crops": tuple(name for name, use in zip(names, positive) if use),
        "exhausted_crops": tuple(name for name, use in zip(names, exhausted) if use),
        "aggregate_beta": float(aggregate_beta),
        "total_cap": total_cap,
        "minimized_cost": cost,
        "marginal_cost": marginal_cost,
    }


def _empty_node_details(node: str, q: float, t: int) -> Dict[str, object]:
    return {
        "node": model_node(node),
        "doy": int(t),
        "qbar": 0.0,
        "diversion": max(float(q), 0.0),
        "minimum_diversion": 0.0,
        "total_augmentation": 0.0,
        "feasible_augmentation": 0.0,
        "infeasible_excess": 0.0,
        "feasible": True,
        "allocation": {},
        "active_crops": tuple(),
        "exhausted_crops": tuple(),
        "unavailable_crops": tuple(),
        "aggregate_beta": 0.0,
        "total_cap": 0.0,
        "minimized_cost": 0.0,
        "marginal_cost": 0.0,
    }


def node_opportunity_cost_details(node: str, q: float, t: int) -> Dict[str, object]:
    """Return exact allocation, cost, marginal cost, and feasibility details."""
    node = model_node(node)
    if node not in ACTIVE_AG_NODES:
        return _empty_node_details(node, q, t)

    spec = crop_cost_spec(t, node)
    qbar = float(spec["qbar"])
    diversion = min(max(float(q), 0.0), qbar)
    augmentation = qbar - diversion
    total_cap = float(spec["total_augmentable"])
    infeasible_excess = max(0.0, augmentation - total_cap)

    if infeasible_excess > _TOL:
        # Retain the boundary allocation as useful diagnostic information, but
        # use an infinite extended-value cost outside the feasible domain.
        boundary = solve_crop_allocation(total_cap, spec["betas"], spec["caps"], spec["crop_names"])
        details = dict(boundary)
        details.update(
            {
                "total_augmentation": augmentation,
                "feasible_augmentation": total_cap,
                "infeasible_excess": infeasible_excess,
                "feasible": False,
                "minimized_cost": float("inf"),
                "marginal_cost": float("inf"),
                "boundary_cost": float(boundary["minimized_cost"]),
            }
        )
    else:
        details = solve_crop_allocation(augmentation, spec["betas"], spec["caps"], spec["crop_names"])

    details.update(
        {
            "node": node,
            "doy": int(t),
            "qbar": qbar,
            "diversion": diversion,
            "minimum_diversion": float(spec["minimum_diversion"]),
            "unavailable_crops": spec["unavailable_crops"],
        }
    )
    return details
