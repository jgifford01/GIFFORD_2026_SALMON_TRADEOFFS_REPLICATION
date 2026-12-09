"""Value of life cycle information: specifications A-F scored with the full model.

See Section 4.5 and Appendix A.2 (Eqs. A14-A16).
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import model.derivatives as md
from analysis.s4_1_policies import WTP_CASES as _WTP_GRID
from figures.curtailment_panels import STYLE_MAP, get_palette_colors
from model.ag_opportunity_cost import ACTIVE_AG_NODES, crop_cost_spec, node_opportunity_cost_details
from model.curtailment import CurtailmentTiming
from model.optimize import FLOW_SCALE, build_agmax_diversion_path, build_season_problem, week_to_doy
from model.settings import AF_PER_CFS_WEEK, DECISION_WEEKS, HYDROGRAPH_SCENARIOS, SHARE_START_WEEK
from paths import INFO_FLEX_DIR, WTP_DIR

WTP_CASES = tuple(_WTP_GRID.items())


def setup(ctx) -> dict:
    """Ag-max origin: basin, reach flows, exact flow Jacobians and Ag-max diversions."""
    basin, route = ctx["basin"], ctx["route"]
    dirs = md.build_directions(DECISION_WEEKS, ACTIVE_AG_NODES)
    jac = md.direction_reach_jacobians(basin, route, dirs)
    base = {r: np.asarray(q, float) for r, q in route["reach_flow_path"].items()}
    return {
        "basin": basin,
        "dirs": dirs,
        "base": base,
        "J": jac,
        "d0": np.array([float(ctx["agmax_diversion_path"][d.week][d.zone]) for d in dirs]),
        "doys": np.array([week_to_doy(d.week) for d in dirs]),
        "zones": np.array([d.zone for d in dirs]),
    }


def flows(S, x):
    return {r: S["base"][r] + S["J"][r] @ x for r in S["base"]}


def crop_cost(S, x) -> float:
    """Exact crop opportunity cost of augmentation x relative to Ag-max."""
    total = 0.0
    for k, d in enumerate(S["dirs"]):
        if x[k] > 0:
            hi = node_opportunity_cost_details(d.zone, S["d0"][k] - x[k], S["doys"][k])["minimized_cost"]
            lo = node_opportunity_cost_details(d.zone, S["d0"][k], S["doys"][k])["minimized_cost"]
            total += hi - lo
    return total


def capacity_components(S) -> list[dict]:
    """Per (reach, stage, week) capacity pieces with their life-cycle weight w and curvature data."""
    vm = S["basin"].valuation_model
    spec = vm.pooled_pressure_spec(S["basin"].reach_lengths)
    K_i, alpha, groups = [], [], []
    for t in spec["flow_dependent_terms"]:
        w = t["week"]
        parts = []
        for c in t["components"]:
            q = np.array([S["base"][c["reach"]][w]])
            wua, w1, w2 = vm._bounded_wua_derivatives(q, p=c["p"], W_max=c["W_max"], q_sat=c["q_sat"])
            row = S["J"][c["reach"]][w]
            parts.append(
                dict(
                    reach=c["reach"],
                    stage=t["stage"],
                    week=w,
                    K=c["c"] * float(wua[0]),
                    dK=c["c"] * float(w1[0]) * row,
                    d2K=c["c"] * float(w2[0]) * np.outer(row, row),
                )
            )
        K_i.append(sum(p["K"] for p in parts))
        alpha.append(t["alpha"])
        groups.append(parts)
    K_i, alpha = np.array(K_i), np.array(alpha)
    theta = spec["constant_pressure"] + np.sum(alpha / K_i)
    ns = spec["nstar_scale"]
    w = ns * alpha / (theta**2 * K_i**2)
    flat = []
    for i, parts in enumerate(groups):
        for p in parts:
            p["w"], p["term"] = w[i], i
            flat.append(p)
    return flat


def wmax_gfr(hydro, label, wtp) -> float:
    return float(
        pd.read_csv(WTP_DIR / f"season_summary_wmax_{hydro}_{label}_{wtp:.2f}.csv").iloc[0]["gains_from_reallocation"]
    )


INFORMATION_ORDER = ("flow_only", "basin", "reach", "reach_week", "stage_reach_week", "full")
# Panel letters and short names as in Table A1.
INFORMATION_LABELS = (
    "A. Uniform\nstreamflow",
    "B. Uniform\nhabitat",
    "C. Reach",
    "D. Reach,\nweek",
    "E. Reach, week,\nlife stage",
    "F. Life cycle\ninteractions",
)


def evaluate(context, S, x):
    path = {w: q.copy() for w, q in context["agmax_diversion_path"].items()}
    for d, a in zip(S["dirs"], x):
        path[d.week][d.zone] -= a
    basin = context["basin"]
    route = basin.route_season(
        context["inflow_path"], diversion_path=path, fixed_withdrawal_path=context["agmax_fixed_withdrawal_path"]
    )
    for name, expected in (
        ("actual_diversion_path", path),
        ("actual_fixed_withdrawal_path", context["agmax_fixed_withdrawal_path"]),
    ):
        assert max(abs(route[name][w][k] - v) for w, row in expected.items() for k, v in row.items()) < 1e-3
    gap, reach = max((np.max(np.abs(q - route["reach_flow_path"][r])), r) for r, q in flows(S, x).items())
    if gap > 1e-3:
        raise ValueError(f"Routing discrepancy at {reach}: {gap:g} cfs")
    return basin.valuation_model.evaluate_pooled_season(route["reach_flow_path"], basin.reach_lengths)["nstar"]


def plot_welfare(results, path):
    """Plot realized gains relative to full Taylor within each scenario."""
    order, labels = list(INFORMATION_ORDER), INFORMATION_LABELS
    fig = Figure(figsize=(7.5, 3.2))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    handles = []
    colors = get_palette_colors()
    for label, wtp in WTP_CASES:
        color = colors[label]
        scenario = results.loc[results.WTP.eq(wtp)]
        handles.append(Line2D([], [], color=color, label=r"$\$" + f"{wtp:,.0f}".replace(",", "{,}") + r"/N^{*}$"))
        for hydro, style in STYLE_MAP.items():
            gains = scenario.loc[scenario.hydro.eq(hydro)].set_index("allocation").loc[order, "welfare"]
            ax.plot(range(len(order)), 100 * gains / gains.loc["full"], style, color=color, alpha=0.95)
    ax.set(
        xticks=range(len(order)),
        xticklabels=labels,
        ylabel="Share of GFR (%)",
        xlim=(0, len(order) - 1),
        ylim=(0, 100),
        yticks=[0, 25, 50, 75, 100],
    )
    ax.grid(True, linestyle="--", alpha=0.5)
    handles.extend(
        Line2D([], [], color="0.2", ls=STYLE_MAP[hydro], label=label)
        for hydro, label in (("medoid", r"Medoid ($y^*$)"), ("drought", "Drought (y\u0332)"))
    )
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=[0, 0.17, 1, 1])
    fig.savefig(path, dpi=180, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")


def compute_results(*, include_fixed_share=False):
    rows, checks = [], []
    for hydro in HYDROGRAPH_SCENARIOS:
        context = md.build_agmax_context(hydro)
        S = setup(context)
        basin, inflow = context["basin"], context["inflow_path"]
        fixed = context["agmax_fixed_withdrawal_path"]
        requested = build_agmax_diversion_path(basin, sorted(inflow), DECISION_WEEKS)
        deriv = md.season_abundance_derivatives(basin, S["base"])
        flow_jac = md.stacked_jacobian(S["J"], deriv["reaches"])
        g, H = flow_jac.T @ deriv["gradient"], flow_jac.T @ deriv["hessian"] @ flow_jac
        # At fixed withdrawals, reducing a diversion adds water downstream.
        minimum = np.array([crop_cost_spec(doy, d.zone)["minimum_diversion"] for d, doy in zip(S["dirs"], S["doys"])])
        feasible = S["d0"] > minimum + 1e-6
        flow_gradient = np.full_like(g, g[feasible].mean() if feasible.any() else 0.0)
        inputs = dict(policy_mode="nmax", agmax_diversion_path=requested, fixed_withdrawal_path=fixed)
        model = build_season_problem(basin, inflow, DECISION_WEEKS, **inputs)
        fixed_model = None
        if include_fixed_share:
            timing = CurtailmentTiming("fixed_share", SHARE_START_WEEK, context["agmax_diversion_path"])
            fixed_model = build_season_problem(basin, inflow, DECISION_WEEKS, curtailment=timing, **inputs)

        def solve(matrix, wtp, gradient, model):
            a = S["d0"] - FLOW_SCALE * cp.hstack(
                [model.diversion[basin.flow_spec.diversion_index[d.zone], d.week - 1] for d in S["dirs"]]
            )
            objective = wtp * (gradient @ a - 0.5 * cp.quad_form(a, cp.psd_wrap(-(matrix + matrix.T) / 2)))
            problem = cp.Problem(cp.Maximize((objective - model.agricultural_cost) / 1e5), model.base_constraints)
            problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_feas=1e-10)
            assert problem.status == cp.OPTIMAL, problem.status
            return a.value

        parts = capacity_components(S)

        def pooled_weights(*dimensions):
            def key(p):
                return tuple(p[dimension] for dimension in dimensions)

            buckets = {}
            for p in parts:
                buckets.setdefault(key(p), []).append(p)
            weights = {
                k: np.average([p["w"] for p in group], weights=[p["K"] for p in group])
                for k, group in buckets.items()
                if sum(p["K"] for p in group) > 0
            }
            return tuple(sum(weights.get(key(p), 0) * p[derivative] for p in parts) for derivative in ("dK", "d2K"))

        reach_week_g, reach_week_H = pooled_weights("reach", "week")
        stage_week_g, stage_week_H = pooled_weights("stage", "week")
        basin_g, basin_H = pooled_weights()
        reach_g, reach_H = pooled_weights("reach")
        np.testing.assert_allclose(stage_week_g, g, atol=1e-11, rtol=1e-8)
        habitat = sum(p["w"] * p["d2K"] for p in parts)
        np.testing.assert_allclose(stage_week_H, habitat, atol=1e-11, rtol=1e-8)
        spec = S["basin"].valuation_model.pooled_pressure_spec(S["basin"].reach_lengths)
        groups = [[p for p in parts if p["term"] == i] for i in range(len(spec["flow_dependent_terms"]))]
        K = np.array([sum(p["K"] for p in group) for group in groups])
        J = np.array([sum(p["dK"] for p in group) for group in groups])
        alpha = np.array([term["alpha"] for term in spec["flow_dependent_terms"]])
        theta = spec["constant_pressure"] + sum(alpha / K)
        scale = spec["nstar_scale"]
        pressure_gradient = -alpha / K**2
        omega = -scale * pressure_gradient / theta**2
        curvature = scale * (
            2 * np.outer(pressure_gradient, pressure_gradient) / theta**3 - np.diag(2 * alpha / K**3) / theta**2
        )
        lifecycle = J.T @ curvature @ J
        np.testing.assert_allclose(H, habitat + lifecycle, atol=1e-11, rtol=1e-8)
        np.testing.assert_allclose(g, J.T @ omega, atol=1e-11, rtol=1e-8)
        for matrix in (H, habitat, lifecycle, reach_week_H, basin_H, reach_H):
            assert np.linalg.eigvalsh(matrix)[-1] <= 1e-10
        N0 = evaluate(context, S, np.zeros_like(g))
        np.testing.assert_allclose(N0, scale / theta)
        specifications = (
            (np.zeros_like(H), flow_gradient),
            (basin_H, basin_g),
            (reach_H, reach_g),
            (reach_week_H, reach_week_g),
            (habitat, g),
            (H, g),
        )
        for label, wtp in WTP_CASES:
            ref = wmax_gfr(hydro, label, wtp)
            weekly = pd.read_csv(WTP_DIR / f"season_weekly_wmax_{hydro}_{label}_{wtp:.2f}.csv").set_index("week")
            wmax = S["d0"] - np.array([weekly.loc[d.week, f"actual_diversion_{d.zone}"] for d in S["dirs"]])
            case = {}
            allocations = [
                (name, solve(matrix, wtp, gradient, model))
                for name, (matrix, gradient) in zip(INFORMATION_ORDER, specifications)
            ]
            if fixed_model is not None:
                allocations.extend(
                    (name + "_fixed_share", solve(matrix, wtp, gradient, fixed_model))
                    for name, (matrix, gradient) in zip(INFORMATION_ORDER, specifications)
                )
            for name, x in [*allocations, ("wmax", wmax)]:
                assert np.all(np.isfinite(x)) and min(x) >= -1e-6 and max(x - S["d0"]) < 1e-4
                dn = evaluate(context, S, x) - N0
                cost = crop_cost(S, x)
                gain = wtp * dn - cost
                assert np.isfinite(gain)
                case[name] = dict(
                    AF=x.sum() * AF_PER_CFS_WEEK, dN=dn, cost=cost, welfare=gain, pct_wmax=100 * gain / ref
                )
                if name in ("full", "wmax"):
                    error = g @ x + 0.5 * x @ H @ x - dn
                    checks.append(
                        dict(
                            hydro=hydro,
                            WTP=wtp,
                            allocation=name,
                            taylor_dN_error=error,
                            taylor_welfare_error=wtp * error,
                            absolute_allocation_gap_AF=np.abs(x - wmax).sum() * AF_PER_CFS_WEEK,
                        )
                    )
            np.testing.assert_allclose(case["wmax"]["welfare"], ref, atol=1.0, rtol=1e-4)
            case["full_minus_fixed"] = {k: case["full"][k] - case["stage_reach_week"][k] for k in case["full"]}
            case["week_minus_reach"] = {k: case["reach_week"][k] - case["reach"][k] for k in case["full"]}
            case["stage_minus_reach_week"] = {
                k: case["stage_reach_week"][k] - case["reach_week"][k] for k in case["full"]
            }
            case["wmax_minus_full"] = {k: case["wmax"][k] - case["full"][k] for k in case["full"]}
            case["flow_only"]["flow_value_dollars_per_af"] = wtp * flow_gradient[0] / AF_PER_CFS_WEEK
            rows.extend(dict(hydro=hydro, WTP=wtp, allocation=name, **row) for name, row in case.items())
    return pd.DataFrame(rows), pd.DataFrame(checks)


def run():
    results, checks = compute_results()
    data_dir = INFO_FLEX_DIR / "information_value"
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("results", results), ("checks", checks)):
        frame.to_csv(data_dir / f"{name}.csv", index=False)
        print(frame.round(4).to_string(index=False))
    plot_welfare(results, data_dir / "cumulative_welfare.png")


if __name__ == "__main__":
    run()
