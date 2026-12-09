"""Elasticities of the W-max solution.

See Appendix A.6 and Figure A3. Writes results/sensitivity/sensitivity.csv.
"""

from __future__ import annotations

import contextlib
import io
import os

import numpy as np
import pandas as pd

from analysis.s4_1_policies import (
    BIOLOGICAL_WEEKS,
    DECISION_WEEKS,
    CENTRAL_WTP_LABEL,
    WTP_CASES,
    build_inflow_path,
    build_non_ag_withdrawal_path,
)
from analysis.s4_4_shadow_values import DUAL_ZERO_TOL
from model.ag_opportunity_cost import ACTIVE_AG_NODES
from model.network import RiverNetwork
from model.optimize import build_agmax_diversion_path, solve_seasonal_allocation, week_to_doy

from paths import SENSITIVITY_DIR  # noqa: E402

OUTPUT_DIR = str(SENSITIVITY_DIR)
OUTPUT_FILE = "sensitivity.csv"
WTP = WTP_CASES[CENTRAL_WTP_LABEL]
HYDROGRAPHS = ("medoid", "drought")
N_WEEKS = 52
SHADOW_VALUE_TOL = 1e-6  # weeks at or below this have no value and no response
CURTAILMENT_TOL_CFS = 1e-6  # snap conic solver residuals at binding diversion bounds

STREAMFLOW = "streamflow"  # irrigation-season flow in every valued reach, scaled proportionally
PARAMETERS = (
    "marine_survival",  # enters only through phi_hat
    "overwinter_survival",
    "egg_to_fry_survival",
    "rearing_survival",
    "spawning_survival",
    "fecundity",  # spawning density is proportional to f in the model
    "spawning_density",
    "rearing_density",
    "wua_p_spawning",  # WUA curvature exponent
    "wua_p_rearing",
    "mainstem_capacity_share",  # modeled population's share of mainstem habitat
)
# Crop-cost parameters: build_table keyword and its baseline value.
COST_PARAMETERS = {
    "pear_ratio": ("pear_ratio", None),  # None: the table's own r
    "postharvest_share": ("share", None),
    "fruit_price": ("fruit_price_scale", 1.0),
    "hay_coefficient": ("hay_scale", 1.0),
}
COST_STEP = 1e-3  # log step for the central difference
SURVIVAL_STAGE = {
    "overwinter_survival": "Overwinter",
    "egg_to_fry_survival": "Egg_to_Fry",
    "rearing_survival": "Rearing",
    "spawning_survival": "Spawning",
}
DENSITY_STAGE = {"spawning_density": "Spawning", "rearing_density": "Rearing"}
WUA_P_STAGE = {"wua_p_spawning": "Spawning", "wua_p_rearing": "Rearing"}


def cost_log_derivatives() -> dict:
    """d ln cbar / d ln x for each cost parameter: {parameter: DataFrame by DOY, crop columns}."""
    from data_prep.s3_4_crop_costs import POSTHARVEST_LOSS_SHARE, build_table, load_fruit_inputs

    base_values = {"pear_ratio": load_fruit_inputs()["lopez_ratio"], "share": POSTHARVEST_LOSS_SHARE}
    out = {}
    for parameter, (keyword, base) in COST_PARAMETERS.items():
        x0 = base_values[keyword] if base is None else base
        hi = build_table(**{keyword: x0 * np.exp(COST_STEP)})
        lo = build_table(**{keyword: x0 * np.exp(-COST_STEP)})
        doy = pd.to_datetime(hi["DATE"], format="%d-%b").dt.dayofyear
        crops = [c for c in hi.columns if c != "DATE"]
        g = (np.log(hi[crops].astype(float)) - np.log(lo[crops].astype(float))) / (2 * COST_STEP)
        out[parameter] = g.fillna(0.0).set_index(doy.to_numpy())
    return out


def cost_shift(cost: dict, g: pd.DataFrame, doy: int) -> float:
    """d ln MC / d ln x at fixed total curtailment: free-crop shares times d ln cbar."""
    from model.ag_opportunity_cost import _AC_COLUMNS

    allocation = cost["allocation"]
    free = [c for c in cost["active_crops"] if c not in cost["exhausted_crops"]]
    total = sum(allocation[c] for c in free)
    if total <= 0.0:
        return 0.0
    row = g.iloc[int(np.argmin(np.abs(g.index.to_numpy() - doy)))]
    return sum(allocation[c] / total * float(row[_AC_COLUMNS[c]]) for c in free)


def solve_wmax(hydrograph, wtp):
    basin = RiverNetwork(hydrograph=hydrograph)
    inflow_path = build_inflow_path(hydrograph=hydrograph)
    with contextlib.redirect_stdout(io.StringIO()):
        result = solve_seasonal_allocation(
            basin=basin,
            inflow_path=inflow_path,
            decision_weeks=DECISION_WEEKS,
            policy_mode="wmax",
            WTP=wtp,
            agmax_diversion_path=build_agmax_diversion_path(basin, BIOLOGICAL_WEEKS, DECISION_WEEKS),
            extra_inflows_path=None,
            fixed_withdrawal_path=build_non_ag_withdrawal_path(basin, inflow_path),
            solver="CLARABEL",
            # Extra equilibration resolves small spurious duals in low-value weeks.
            solver_options={"equilibrate_max_iter": 30, "tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9, "tol_feas": 1e-9},
        )
    if not result["success"]:
        raise RuntimeError(f"W-max solve failed ({hydrograph}): {result['message']}")
    return basin, result


def downstream_reaches(basin, node):
    """Valued reaches that water added at ``node`` flows through."""
    reaches, current = [], node
    while basin.G.out_degree(current):
        nxt = next(iter(basin.G.successors(current)))
        reach = basin.G[current][nxt].get("reach")
        if reach in basin.valuation_model.wua_files:
            reaches.append(reach)
        current = nxt
    return reaches


def component_terms(vm, lengths, flows):
    """Every reach component of every pooled stage-week term at the solved flows."""
    spec = vm.pooled_pressure_spec(lengths)
    rows = []
    for i, term in enumerate(spec["flow_dependent_terms"]):
        stage, week = term["stage"], term["week"]
        for comp in term["components"]:
            p, W_max, q_sat = comp["p"], comp["W_max"], comp["q_sat"]
            q = flows[comp["reach"]][week]
            u = min(max(q / q_sat, 0.0), 1.0)
            wua, wua_slope, _ = vm._bounded_wua_derivatives(q, p, W_max, q_sat)
            rows.append(
                dict(
                    term=i,
                    stage=stage,
                    k=vm.life_stage_vector.index(stage),
                    week=week,
                    reach=comp["reach"],
                    mainstem=comp["reach"] in vm.mainstem_reaches,
                    alpha=term["alpha"],
                    c=comp["c"],
                    W=float(wua),
                    W_slope=float(wua_slope),
                    u=u,
                    p=p,
                    elapsed=vm._pooled_elapsed[stage][week],
                    duration=vm._pooled_duration[stage],
                )
            )
    return pd.DataFrame(rows), float(spec["constant_pressure"])


def log_derivatives(vm, T, parameter):
    """d ln(.) / d ln(parameter) of s, alpha, delta, W and W'."""
    n = len(T)
    d_alpha, d_delta, d_W, d_W_slope = (np.zeros(n) for _ in range(4))
    phi_hat = vm.marine_survival * np.prod([vm.stage_survival[s] for s in vm.life_stage_vector])
    s = phi_hat - 1.0 / vm.fecundity
    eps_s = 0.0
    k, stage = T["k"].to_numpy(), T["stage"].to_numpy()

    if parameter == "marine_survival":
        eps_s = phi_hat / s
    elif parameter in SURVIVAL_STAGE:
        target = vm.life_stage_vector.index(SURVIVAL_STAGE[parameter])
        eps_s = phi_hat / s
        own = k == target  # alpha = phi_l * p^(elapsed / duration) within the stage
        d_alpha[own] = (T["elapsed"] / T["duration"]).to_numpy()[own]
        d_alpha[k > target] = 1.0  # later stages carry p in phi_l
    elif parameter == "fecundity":
        eps_s = (1.0 / vm.fecundity) / s
        d_delta[stage == "Spawning"] = 1.0
    elif parameter in DENSITY_STAGE:
        d_delta[stage == DENSITY_STAGE[parameter]] = 1.0
    elif parameter in WUA_P_STAGE:
        m = (stage == WUA_P_STAGE[parameter]) & (T["u"].to_numpy() < 1.0)
        u, p = T["u"].to_numpy()[m], T["p"].to_numpy()[m]
        log_power = p * np.log1p(-u)
        # The log derivative of WUA tends to one as flow approaches zero.
        d_W[m] = np.divide(-np.exp(log_power) * log_power, -np.expm1(log_power), out=np.ones_like(u), where=u > 0.0)
        d_W_slope[m] = 1.0 + log_power
    elif parameter == "mainstem_capacity_share":
        d_delta[T["mainstem"].to_numpy()] = 1.0
    return eps_s, d_alpha, d_delta, d_W, d_W_slope


def abundance_log_derivative(vm, T, constant_pressure, parameter):
    """d ln N* / d ln(parameter) at fixed flows, with N* = s / theta."""
    term = T["term"].to_numpy()
    n_terms = term.max() + 1
    alpha = T.groupby("term")["alpha"].first().to_numpy()
    cW = (T["c"] * T["W"]).to_numpy()
    K = np.bincount(term, weights=cW, minlength=n_terms)
    theta = constant_pressure + np.sum(alpha / K)
    eps_s, d_alpha, d_c, d_W, _ = log_derivatives(vm, T, parameter)
    d_lnK = np.bincount(term, weights=cW * (d_c + d_W), minlength=n_terms) / K
    d_alpha_t = np.zeros(n_terms)
    d_alpha_t[term] = d_alpha
    return eps_s - np.sum(alpha / K * (d_alpha_t - d_lnK)) / theta


def zone_shadow_values(vm, T, constant_pressure, zone_reaches, wtp, parameter=None):
    """Weekly shadow values by zone, or their d / d ln(parameter)."""
    term = T["term"].to_numpy()
    n_terms = term.max() + 1
    alpha = T.groupby("term")["alpha"].first().to_numpy()
    cW = (T["c"] * T["W"]).to_numpy()
    cWs = (T["c"] * T["W_slope"]).to_numpy()
    K = np.bincount(term, weights=cW, minlength=n_terms)
    theta = constant_pressure + np.sum(alpha / K)
    phi_hat = vm.marine_survival * np.prod([vm.stage_survival[s] for s in vm.life_stage_vector])
    s = phi_hat - 1.0 / vm.fecundity
    scale = wtp * s / theta**2
    q = alpha[term] / K[term] ** 2 * cWs  # per-component slope weight
    weeks, reaches = T["week"].to_numpy(), T["reach"].to_numpy()

    def by_zone(weights):
        return {
            z: np.bincount(weeks[np.isin(reaches, rs)], weights=weights[np.isin(reaches, rs)], minlength=N_WEEKS)
            for z, rs in zone_reaches.items()
        }

    if parameter is None:
        return {z: scale * v for z, v in by_zone(q).items()}, theta
    eps_s, d_alpha, d_c, d_W, d_W_slope = log_derivatives(vm, T, parameter)
    d_lnK = np.bincount(term, weights=cW * (d_c + d_W), minlength=n_terms) / K
    d_alpha_t = np.zeros(n_terms)
    d_alpha_t[term] = d_alpha
    eps_theta = np.sum(alpha / K * (d_alpha_t - d_lnK)) / theta
    base = by_zone(q)
    dq = by_zone(q * (d_alpha - 2.0 * d_lnK[term] + d_c + d_W_slope))
    return {z: scale * (base[z] * (eps_s - 2.0 * eps_theta) + dq[z]) for z in zone_reaches}


def case_sensitivity(hydrograph, wtp):
    basin, result = solve_wmax(hydrograph, wtp)
    vm = basin.valuation_model
    paths = result["paths"]
    flows = {r: np.asarray(v, float) for r, v in paths["reach_flow_path"].items()}
    duals = result["duals"]["node_balance_path"]
    zone_reaches = {zone: downstream_reaches(basin, zone) for zone in ACTIVE_AG_NODES}
    lengths = basin.reach_lengths
    T, constant_pressure = component_terms(vm, lengths, flows)

    # 1. Shadow values, checked against theta and the solver duals.
    lam, theta = zone_shadow_values(vm, T, constant_pressure, zone_reaches, wtp)
    reference = vm.pooled_abundance_derivatives(flows, lengths)
    if not np.isclose(theta, reference["theta"], rtol=1e-10):
        raise RuntimeError("pooled theta mismatch")
    for zone in ACTIVE_AG_NODES:
        dual = np.array([float(duals[w][zone]) for w in DECISION_WEEKS])
        dual[(dual < 0) & (dual >= -DUAL_ZERO_TOL)] = 0.0
        analytic = lam[zone][np.asarray(DECISION_WEEKS) - 1]
        if not np.allclose(analytic, dual, rtol=1e-3, atol=1e-4):
            raise RuntimeError(f"Shadow value does not match the dual ({hydrograph}, {zone})")

    active = [(z, w) for z in ACTIVE_AG_NODES for w in DECISION_WEEKS if lam[z][w - 1] > SHADOW_VALUE_TOL]

    # 2. Use the crop active sets at the actual diversions (including any
    # duty shortfall already present at Ag-max) to obtain local cost curvature.
    costs = [paths["crop_allocation_path"][w][z] for z, w in active]
    actual_diversions = np.array([paths["actual_diversion_path"][w][z] for z, w in active])
    augmentation = np.array([paths["optimal_augmentation_path"][w][z] for z, w in active])
    augmentation[augmentation <= CURTAILMENT_TOL_CFS] = 0.0
    min_diversions = np.array([cost["minimum_diversion"] for cost in costs])
    free = (augmentation > 0.0) & (actual_diversions > min_diversions + CURTAILMENT_TOL_CFS)
    cost_curvature = 2.0 * np.array([cost["aggregate_beta"] for cost in costs])
    E = np.zeros((len(reference["gradient"]), len(active)))
    for j, (z, w) in enumerate(active):
        for r in zone_reaches[z]:
            if (r, w - 1) in reference["index"]:
                E[reference["index"][(r, w - 1)], j] = 1.0
    if not np.allclose(E.T @ (wtp * reference["gradient"]), [lam[z][w - 1] for z, w in active], rtol=1e-9, atol=1e-9):
        raise RuntimeError("Shadow value does not match the pooled gradient")
    H = E.T @ (wtp * reference["hessian"]) @ E
    system = np.diag(cost_curvature[free]) - H[np.ix_(free, free)]
    np.linalg.cholesky(system)  # raises if the local net cost curvature is not positive definite

    # 3. Add the indirect response of marginal benefits to re-optimization.
    # Biological parameters shift marginal benefit (direct); cost parameters shift
    # marginal cost (cost_shift) at the free margins, where MC equals the shadow value.
    cost_g = cost_log_derivatives()
    values = np.array([lam[z][w - 1] for z, w in active])
    nstar = reference["nstar"]
    abundance_gradient = E.T @ reference["gradient"]  # dN*/da on the active margins
    # Streamflow: a proportional increase in every valued reach's flow during the
    # irrigation season, d / d ln q = q . grad, with q the W-max flows.
    q = np.zeros(len(reference["gradient"]))
    for (r, week), k in reference["index"].items():
        if week + 1 in DECISION_WEEKS:
            q[k] = flows[r][week]
    rows = []
    for parameter in (STREAMFLOW, *PARAMETERS, *COST_PARAMETERS):
        if parameter == STREAMFLOW:
            direct_abundance = float(reference["gradient"] @ q) / nstar
            direct = E.T @ (wtp * reference["hessian"] @ q)
            rhs = direct
        elif parameter in COST_PARAMETERS:
            direct_abundance = 0.0
            direct = np.zeros(len(active))
            d_mc = np.array(
                [values[j] * cost_shift(costs[j], cost_g[parameter], week_to_doy(w)) for j, (_, w) in enumerate(active)]
            )
            rhs = -d_mc
        else:
            direct_abundance = abundance_log_derivative(vm, T, constant_pressure, parameter)
            d_lam = zone_shadow_values(vm, T, constant_pressure, zone_reaches, wtp, parameter)
            direct = np.array([d_lam[z][w - 1] for z, w in active])
            rhs = direct
        da = np.zeros(len(active))
        da[free] = np.linalg.solve(system, rhs[free])
        total = direct + H @ da
        abundance_elasticity = direct_abundance + float(abundance_gradient @ da) / nstar
        for i, (z, w) in enumerate(active):
            value, a = lam[z][w - 1], augmentation[i]
            rows.append(
                dict(
                    hydrograph=hydrograph,
                    zone=z,
                    week=w,
                    doy=week_to_doy(w),
                    parameter=parameter,
                    shadow_value=value,
                    augmentation=a,
                    shadow_elasticity=total[i] / value,
                    augmentation_elasticity=da[i] / a if a > 0.0 else np.nan,
                    abundance_elasticity=abundance_elasticity,
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = pd.concat([case_sensitivity(h, WTP) for h in HYDROGRAPHS], ignore_index=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} rows to {path}")
