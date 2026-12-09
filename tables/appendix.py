"""Tables A2, A3, A5, A8 and A9."""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

import data_prep.a5_hay_costs as ag
from analysis.s4_1_policies import build_inflow_path, build_non_ag_withdrawal_path
from data_prep.s3_3_wua_params import estimate_parameters
from model.ag_opportunity_cost import ACTIVE_AG_NODES, CROP_NAMES, crop_cost_spec
from model.settings import DECISION_WEEKS
from model.network import RiverNetwork
from model.optimize import week_to_doy
from paths import INPUTS, TABLES

OUT_DIR = TABLES
PAPER_NAMES = {"DI1": "DI", "RHC": "RIHC", "RI": "RI1"}  # model id -> manuscript label
CROP_LABELS = {"PEAR": "Pear", "APPLE": "Apple", "CHERRY": "Cherry", "ALFALFA": "Alfalfa/grass hay"}
FIXED_NODES = ("DI1", "DI2", "DP", "HI")


def _name(label) -> str:
    return PAPER_NAMES.get(label, label)


def _date(week: int) -> str:
    day = pd.Timestamp(2001, 1, 1) + pd.Timedelta(days=week_to_doy(week) - 1)
    return f"{day.strftime('%b')}~{day.day}"


def _write(name: str, body: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / name).write_text(body + "\n")
    print(f"% Saved: {OUT_DIR / name}")


# Manuscript row order: downstream along the Wenatchee, each tributary listed where it joins.
EDGE_ORDER = (
    ("XW", "JW1"),
    ("XI", "DI1"),
    ("DI1", "JS"),
    ("XS", "JS"),
    ("JS", "DI2"),
    ("DI2", "HI"),
    ("HI", "S2"),
    ("S2", "RH"),
    ("RH", "JW1"),
    ("JW1", "JW2-1"),
    ("JW2-1", "JW2-2"),
    ("XC", "DC"),
    ("DC", "JW2-2"),
    ("JW2-2", "JW3-1"),
    ("XP", "DP"),
    ("DP", "JW3-1"),
    ("JW3-1", "DH"),
    ("DH", "JW3-2"),
    ("XM", "DM"),
    ("DM", "JW3-2"),
    ("JW3-2", "OUT"),
)


def edge_table() -> str:
    basin = RiverNetwork()
    edges = {(u, v): data for u, v, data in basin.G.edges(data=True)}
    if set(edges) != set(EDGE_ORDER):
        raise RuntimeError(f"EDGE_ORDER does not match the model network: {set(edges) ^ set(EDGE_ORDER)}")
    rows = []
    unnamed = {("XW", "JW1"): "Wenatchee In", ("DI2", "HI"): "Hatchery intake"}
    for u, v in EDGE_ORDER:
        data = edges[(u, v)]
        reach = data.get("reach")
        label = unnamed.get((u, v), "--") if reach is None else _name(reach).replace("_", " ")
        dist = data.get("distance")
        rows.append(f"{_name(u)} & {_name(v)} & {label} & {'--' if dist is None else f'{dist:.1f}'} \\\\")
    return "\n".join(
        [
            r"\centering",
            r"\setlength{\tabcolsep}{6pt}",
            r"\renewcommand{\arraystretch}{0.9}",
            r"",
            r"\begin{tabularx}{\textwidth}{XXXX}",
            r"\midrule\midrule",
            r"\textsc{From Node} & \textsc{To Node} & \textsc{Reach Name} & ",
            r"\multicolumn{1}{>{\raggedleft\arraybackslash}X}{\textsc{Length (kft)}} \\",
            r"\midrule",
            *rows,
            r"\midrule",
            r"\end{tabularx}",
        ]
    )


def fixed_withdrawal_table() -> str:
    paths = {}
    for hydrograph in ("medoid", "drought"):
        basin = RiverNetwork(hydrograph=hydrograph)
        paths[hydrograph] = build_non_ag_withdrawal_path(basin, build_inflow_path(hydrograph))
    rows = []
    for week in DECISION_WEEKS:
        cells = [f"{paths[h][week][n]:.1f}" for h in ("medoid", "drought") for n in FIXED_NODES]
        rows.append(f"{_date(week)} & " + " & ".join(cells) + r" \\")
    head = " & ".join(rf"\textsc{{{_name(n)}}}" for n in FIXED_NODES)
    return "\n".join(
        [
            r"\centering",
            r"\begin{tabularx}{\linewidth}{l*{8}{>{\centering\arraybackslash}X}}",
            r"\midrule\midrule",
            r" & \multicolumn{4}{c}{\textsc{Medoid} (\(y^*\))} & \multicolumn{4}{c}{\textsc{Drought} (\(\underline y\))} \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
            rf"\textsc{{Week of}} & {head} & {head} \\",
            r"\midrule",
            *rows,
            r"\midrule",
            r"\end{tabularx}",
        ]
    )


def quad_param_table() -> str:
    lines = []
    n_weeks = len(DECISION_WEEKS)
    for node in ACTIVE_AG_NODES:
        for crop in CROP_NAMES:
            duty, ac = [], []
            for week in DECISION_WEEKS:
                spec = crop_cost_spec(week_to_doy(week), node)
                if crop in spec["crop_names"]:
                    duty.append(float(spec["crop_duties"][crop]))
                    ac.append(float(spec["average_costs"][crop]))
            if not duty:
                continue
            duty, ac = np.array(duty), np.array(ac)
            oc = ac * duty
            beta = ac / duty
            lines.append(
                f"{_name(node)} & {CROP_LABELS[crop]} & {len(duty)}/{n_weeks} & {duty.mean():.2f} & "
                f"{duty.sum():.2f} & {ac.mean():,.0f} & {oc.mean():,.0f} & {oc.sum():,.0f} & {beta.mean():,.0f} \\\\"
            )
        lines.append(r"\midrule")
    body = "\n".join(lines).replace(",", "{,}")
    return "\n".join(
        [
            r"\centering",
            r"\begin{tabularx}{\linewidth}{ll*{7}{>{\centering\arraybackslash}X}}",
            r"\midrule\midrule",
            r"\textsc{Node} & \textsc{Crop} & \textsc{Avail.} & \textsc{Mean duty} & \textsc{Seasonal duty} & "
            r"\textsc{Mean} \(\bar c\) & \textsc{Mean OC} & \textsc{Seasonal OC} & \textsc{Mean} \(\beta\) \\",
            r"\midrule",
            body,
            r"\end{tabularx}",
        ]
    )


def wua_fit_table() -> str:
    with contextlib.redirect_stdout(io.StringIO()):
        _params, diagnostics = estimate_parameters(INPUTS)
    rows = []
    for _, r in diagnostics.iterrows():
        rows.append(
            f"{_name(r['location'])} & {r['stage']} & {r['p']:.3f} & {r['W_max']:,.0f} & {r['q_sat']:,.0f} & "
            f"{int(r['n'])} & {r['rmse']:,.2f} & {r['r_squared']:.3f} \\\\".replace(",", "{,}")
        )
    return "\n".join(
        [
            r"\centering",
            r"\begin{tabularx}{\linewidth}{ll*{6}{>{\centering\arraybackslash}X}}",
            r"\midrule\midrule",
            r"\textsc{Reach} & \textsc{Stage} & \(\rho\) & \(\bar H\) & \(q^{\mathrm{sat}}\) & \(n\) & \textsc{RMSE} & \(R^2\) \\",
            r" & & & (ft\(^2\)/kft) & (cfs) & & (ft\(^2\)/kft) & \\",
            r"\midrule",
            *rows,
            r"\midrule",
            r"\end{tabularx}",
        ]
    )


def alfalfa_table() -> str:
    data = ag.load_pauses()
    est = ag.estimate(data)
    kappa, se = est["slope"].astype(float), est["se_cluster"].astype(float)
    fmt = lambda v: f"{v:,.2f}".replace(",", "{,}")
    return "\n".join(
        [
            r"\begin{tabularx}{\textwidth}{l*{8}{>{\centering\arraybackslash}X}}",
            r"\midrule\midrule",
            r" & \multicolumn{8}{c}{\textsc{Half-month simulation periods}} \\",
            " & " + " & ".join(rf"\textsc{{{p}}}" for p in ag.PERIODS) + r" \\",
            r"\midrule",
            r"\(\bar c_{h}\) & " + " & ".join(fmt(kappa[p]) for p in ag.PERIODS) + r" \\",
            " & " + " & ".join(f"({fmt(se[p])})" for p in ag.PERIODS) + r" \\",
            r"\midrule",
            r"\end{tabularx}",
        ]
    )


def main() -> None:
    _write("table_a2_edge_list.tex", edge_table())
    _write("table_a3_fixed_withdrawals.tex", fixed_withdrawal_table())
    _write("table_a5_wua_fit.tex", wua_fit_table())
    if ag.CROPSYST_PATH.exists():
        _write("table_a8_alfalfa_table.tex", alfalfa_table())
    else:  # without the CropSyst simulations, keep the shipped table
        print("% Skipped table_a8_alfalfa_table.tex: CropSyst simulations in data/raw/ag_model are not included.")
    _write("table_a9_quad_params.tex", quad_param_table())


if __name__ == "__main__":
    main()
