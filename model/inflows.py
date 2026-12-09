"""Weekly inflows and fixed withdrawals by hydrograph.

See Sections 3.2 and 3.4.
"""

from typing import Dict

import numpy as np
import pandas as pd

from model.network import JUNIOR_FIXED_WITHDRAWAL_NODES
from model.optimize import build_agmax_diversion_path
from model.settings import BIOLOGICAL_WEEKS, DECISION_WEEKS, hydrograph_is_drought
from paths import INFLOW_DIR

medoid_table = pd.read_csv(INFLOW_DIR / "weekly_medoid_trace.csv")

FLOW_COLS = [
    "discharge_icicle",
    "discharge_plain",
    "discharge_chumstick",
    "discharge_peshastin",
    "discharge_mission",
    "discharge_snow",
]

FLOW_KEY_MAP = {
    "discharge_icicle": "XI",
    "discharge_plain": "XW",
    "discharge_chumstick": "XC",
    "discharge_peshastin": "XP",
    "discharge_mission": "XM",
    "discharge_snow": "XS",
}


def _column_suffix(hydrograph: str) -> str:
    """Map the paper's hydrograph name to the stored lookup-column suffix."""
    hydrograph = str(hydrograph).strip().lower()
    if hydrograph == "medoid":
        return "medoid"
    if hydrograph == "drought":
        return "dry_2015"
    raise ValueError("hydrograph must be 'medoid' or 'drought'.")


def qX_inflows(t, hydrograph="medoid"):
    """Representative-trace inflow forecast on the calendar-week index."""
    suffix = _column_suffix(hydrograph)
    t = int(t)

    # Match on calendar week only
    if t not in medoid_table["week"].values:
        row = medoid_table.iloc[[np.argmin(np.abs(medoid_table["week"] - t))]]
    else:
        row = medoid_table.loc[medoid_table["week"] == t]

    selected_cols = [f"{col}_{suffix}" for col in FLOW_COLS]

    results = row[selected_cols].iloc[0].to_dict()
    results = {k.replace(f"_{suffix}", ""): v for k, v in results.items()}

    inflows_t = {FLOW_KEY_MAP[col]: max(float(results[col]), 0.0) for col in FLOW_COLS}

    return inflows_t


def build_inflow_path(hydrograph: str = "medoid") -> Dict[int, Dict[str, float]]:
    """
    Build a full-year inflow path using the representative medoid trace
    or the observed dry-year trace.
    """
    hydrograph_is_drought(hydrograph)
    return {week: qX_inflows(week, hydrograph=hydrograph) for week in BIOLOGICAL_WEEKS}


def build_non_ag_withdrawal_path(basin, inflow_path) -> Dict[int, Dict[str, float]]:
    """Weekly fixed (non-curtailable) withdrawals for one hydrograph."""
    path = {week: basin.fixed_withdrawals_for_week(week) for week in BIOLOGICAL_WEEKS}
    route = basin.route_season(
        inflow_path,
        diversion_path=build_agmax_diversion_path(basin, BIOLOGICAL_WEEKS, DECISION_WEEKS),
        fixed_withdrawal_path=path,
    )
    for week in BIOLOGICAL_WEEKS:
        for node in JUNIOR_FIXED_WITHDRAWAL_NODES:
            path[week][node] = float(route["actual_fixed_withdrawal_path"][week][node])
    return path
