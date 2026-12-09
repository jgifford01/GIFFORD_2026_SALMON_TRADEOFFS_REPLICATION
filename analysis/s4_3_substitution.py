"""Spatial substitution from the benefit Hessian.

See Section 4.3.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from analysis.s4_1_policies import DECISION_WEEKS, OUTPUT_DIR
from model.derivatives import (
    DEFAULT_ZONES,
    build_agmax_context,
    direction_reach_jacobians,
    season_abundance_derivatives,
    stacked_jacobian,
)
from model.settings import WTP_CASES

BENEFIT_RTOL = 1e-6


def wmax_files(hydrograph, wtp_label, wtp):
    stem = f"wmax_{hydrograph}_{wtp_label}_{wtp:.2f}.csv"
    return tuple(os.path.join(OUTPUT_DIR, f"{kind}_{stem}") for kind in ("season_weekly", "season_summary"))


def build_origin_route(hydrograph, origin, wtp_label):
    """Return the basin and routed allocation for derivatives of N*."""
    context = build_agmax_context(hydrograph)
    basin = context["basin"]
    if origin == "agmax":
        return basin, context["route"]
    if origin != "wmax":
        raise ValueError(f"Unknown origin: {origin!r}")

    wtp = float(WTP_CASES[wtp_label])
    weekly_path, summary_path = wmax_files(hydrograph, wtp_label, wtp)
    weekly = pd.read_csv(weekly_path).set_index("week")
    summary = pd.read_csv(summary_path).iloc[0]
    diversions = {w: dict(d) for w, d in context["agmax_diversion_path"].items()}
    for week in DECISION_WEEKS:
        for zone in DEFAULT_ZONES:
            diversions[week][zone] = float(weekly.loc[week, f"actual_diversion_{zone}"])
    route = basin.route_season(
        context["inflow_path"], diversion_path=diversions, fixed_withdrawal_path=context["agmax_fixed_withdrawal_path"]
    )
    benefit = basin.evaluate_season(route["reach_flow_path"], WTP=wtp)["total_benefit"]
    if not np.isclose(benefit, float(summary["benefit"]), rtol=BENEFIT_RTOL, atol=0.0):
        raise RuntimeError(
            f"{weekly_path} is stale: rebuilt benefit {benefit:,.2f} != "
            f"saved {float(summary['benefit']):,.2f}. Re-run analysis/s4_1_policies.py."
        )
    return basin, route


def gradient_and_hessian(basin, route, directions, flow_shift=None):
    """Node-week gradient and Hessian; flow_shift is an added volume per direction."""
    flows = {r: np.asarray(q, float) for r, q in route["reach_flow_path"].items()}
    jacobians = direction_reach_jacobians(basin, route, directions)
    if flow_shift is not None:
        flows = {r: q + jacobians[r] @ flow_shift for r, q in flows.items()}
    derivative = season_abundance_derivatives(basin, flows)
    J = stacked_jacobian(jacobians, derivative["reaches"])
    return J.T @ derivative["gradient"], J.T @ derivative["hessian"] @ J
