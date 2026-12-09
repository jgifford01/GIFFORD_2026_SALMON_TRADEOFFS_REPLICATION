"""Figure A1."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from data_prep.s3_3_wua_params import STAGES, WUA_FILES, wua_curve
from figures.style import BRACKET_CAP, add_group_bracket
from figures.style import FONT, apply_font_style

apply_font_style()


from paths import FIGURES, INPUTS  # noqa: E402

LOOKUP_DIR = INPUTS
PARAMETER_FILE = LOOKUP_DIR / "wua_param.csv"
DEFAULT_OUTPUT = FIGURES / "figure_a1_wua.pdf"

REACH_GROUPS = {"Wenatchee River": ("RW1", "RW2", "RW3"), "Icicle Creek": ("RI", "RIHC"), "Peshastin Creek": ("RP",)}
REACHES = tuple(reach for group in REACH_GROUPS.values() for reach in group)
XMAX = {"RW1": 5000.0, "RW2": 5000.0, "RW3": 5000.0, "RI": 500.0, "RP": 250.0, "RIHC": 500.0}
YMAX = {"RW1": 130_000.0, "RW2": 130_000.0, "RW3": 130_000.0, "RI": 50_000.0, "RP": 50_000.0, "RIHC": 50_000.0}

STAGE_COLORS = {"Rearing": "#2878B5", "Spawning": "#19B5C5"}


def reach_lengths_by_curve() -> dict[str, list[tuple[str, float]]]:
    """Model habitat reaches (paper names) and lengths (kft) that use each WUA curve."""
    from model.network import RiverNetwork

    basin = RiverNetwork(hydrograph="medoid")
    vm = basin.valuation_model
    out: dict[str, list[tuple[str, float]]] = {}
    for reach, length in basin.reach_lengths.items():
        if reach in vm.wua_files:
            name = "RIHC" if reach == "RHC" else reach
            out.setdefault(vm.wua_parameter_locations[reach], []).append((name, float(length)))
    return out


AUGUST_STYLES = {  # line styles as in the discharge figure: medoid solid, drought dotted
    "medoid": dict(color="0.2", linestyle="-", linewidth=1.0),
    "drought": dict(color="0.2", linestyle=":", linewidth=1.3),
}


def mean_august_flows() -> dict[str, dict[str, float]]:
    """Mean Ag-max flow (cfs) over weeks starting in August, by WUA curve and hydrograph.

    Flows are routed at the Ag-max allocation and length-weighted over the model
    reaches that use each WUA curve.
    """
    from model.derivatives import build_agmax_context
    from figures.style import BASE_DATE

    out: dict[str, dict[str, float]] = {}
    for hydrograph in AUGUST_STYLES:
        context = build_agmax_context(hydrograph)
        basin, route = context["basin"], context["route"]
        vm = basin.valuation_model
        weeks = [int(w) for w in route["weeks"]]
        august = [k for k, w in enumerate(weeks) if (BASE_DATE + pd.Timedelta(days=7 * (w - 1))).month == 8]
        totals: dict[str, list[float]] = {}
        for reach, length in basin.reach_lengths.items():
            if reach in vm.wua_files and float(length or 0.0) > 0.0:
                flow = float(np.mean(np.asarray(route["reach_flow_path"][reach], dtype=float)[august]))
                acc = totals.setdefault(vm.wua_parameter_locations[reach], [0.0, 0.0])
                acc[0] += float(length) * flow
                acc[1] += float(length)
        out[hydrograph] = {location: num / den for location, (num, den) in totals.items()}
    return out


def thousand_sqft_tick(value: float, _position: int) -> str:
    """ft^2 per kft as ft^2 per ft (divide by 1,000)."""
    return f"{value / 1_000:.0f}"


def load_parameters(path: Path = PARAMETER_FILE) -> pd.DataFrame:
    """Load and validate the fitted WUA parameter table."""
    parameters = pd.read_csv(path, encoding="utf-8-sig")
    if "parameter" not in parameters.columns:
        raise ValueError(f"{path} is missing required column 'parameter'.")
    if parameters["parameter"].duplicated().any():
        raise ValueError(f"{path} contains duplicate parameter rows.")

    parameters = parameters.set_index("parameter")
    missing_locations = sorted(set(REACHES) - set(parameters.columns))
    required_rows = {f"Chinook_{stage}_{parameter}" for stage in STAGES for parameter in ("p", "W_max", "q_sat")}
    missing_rows = sorted(required_rows - set(parameters.index))
    if missing_locations or missing_rows:
        raise ValueError(f"{path} is missing locations {missing_locations} " f"or parameter rows {missing_rows}.")

    for location in REACHES:
        parameters[location] = pd.to_numeric(parameters[location], errors="coerce")
        if not np.all(np.isfinite(parameters[location])):
            raise ValueError(f"{path} contains nonnumeric values for {location}.")

    return parameters


def load_observations(location: str) -> pd.DataFrame:
    """Load the observed Chinook WUA values for one location."""
    path = LOOKUP_DIR / WUA_FILES[location]
    observations = pd.read_csv(path, encoding="utf-8-sig")
    required = {"CFS", *(f"Chinook_{stage}" for stage in STAGES)}
    missing = sorted(required - set(observations.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    for column in required:
        observations[column] = pd.to_numeric(
            observations[column].astype(str).str.replace(",", "", regex=False), errors="coerce"
        )
    if observations[list(required)].isna().any().any():
        raise ValueError(f"{path} contains nonnumeric WUA data.")

    observations = observations.sort_values("CFS").reset_index(drop=True)
    if np.any(np.diff(observations["CFS"].to_numpy(dtype=float)) <= 0.0):
        raise ValueError(f"{path} must contain unique, increasing CFS values.")
    return observations


def plot_wua(output: Path = DEFAULT_OUTPUT, show: bool = False) -> Path:
    """Plot observed WUA points and the fitted bounded-power model."""
    parameters = load_parameters()
    # Two rows: Wenatchee River on top; Icicle and Peshastin creeks below.
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 5.0), sharey=False)
    axes = axes.ravel()

    lengths = reach_lengths_by_curve()
    august = mean_august_flows()
    for ax, location in zip(axes, REACHES):
        observations = load_observations(location)
        flow_grid = np.linspace(0.0, XMAX[location], 500)

        for stage in STAGES:
            column = f"Chinook_{stage}"
            p = float(parameters.loc[f"{column}_p", location])
            W_max = float(parameters.loc[f"{column}_W_max", location])
            q_sat = float(parameters.loc[f"{column}_q_sat", location])
            color = STAGE_COLORS[stage]

            fitted_wua = wua_curve(flow_grid, W_max=W_max, p=p, q_sat=q_sat)
            ax.plot(flow_grid, fitted_wua, color=color, linewidth=1.5)

            past_argmax = observations["CFS"] > q_sat
            ax.scatter(
                observations["CFS"],
                observations[column],
                color=np.where(past_argmax, "#a6a6a6", color),
                edgecolors="white",
                linewidths=0.25,
                s=9,
                alpha=0.8,
                zorder=3,
            )

        total = sum(length for _, length in lengths[location])
        ax.set_title(f"{'RI1' if location == 'RI' else location} ({total:.1f} kft)", fontsize=FONT["panel_title"])
        ax.set_xlim(0.0, XMAX[location])
        ax.set_ylim(0.0, YMAX[location])
        ax.yaxis.set_major_formatter(FuncFormatter(thousand_sqft_tick))
        ax.grid(visible=True, which="major", linestyle="--", linewidth=0.5, alpha=0.7)
        for hydrograph, style in AUGUST_STYLES.items():
            ax.axvline(august[hydrograph][location], zorder=2, **style)

    for ax in (axes[0], axes[3]):
        ax.set_ylabel(r"WUA (ft$^2$/ft)")
    for ax in axes[3:]:
        ax.set_xlabel("Flow (cfs)")

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=STAGE_COLORS[stage],
            linewidth=1.5,
            marker="o",
            markersize=3.5,
            markeredgecolor="white",
            markeredgewidth=0.25,
            label=f"Chinook {stage.lower()}",
        )
        for stage in ("Rearing", "Spawning")
    ] + [
        Line2D([0], [0], label=label, **AUGUST_STYLES[hydrograph])
        for hydrograph, label in (
            ("medoid", r"Mean August flow, medoid ($y^*$)"),
            ("drought", r"Mean August flow, drought ($\underset{\_\_}{y}$)"),
        )
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(pad=0.1, w_pad=0.8, h_pad=3.2, rect=[0.0, 0.10, 1.0, 0.93])

    # Bracket caps end above the panel titles by the same gap as titles sit above the panels.
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    axes_by_reach = dict(zip(REACHES, axes))
    for label, group in REACH_GROUPS.items():
        first = axes_by_reach[group[0]]
        title_box = first.title.get_window_extent().transformed(inv)
        gap = title_box.y0 - first.get_position().y1
        bracket_y = title_box.y1 + gap + BRACKET_CAP
        add_group_bracket(fig, [axes_by_reach[reach] for reach in group], label, y=bracket_y)

    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot observed WUA data and fitted bounded-power curves.")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help=f"Output figure path (default: {DEFAULT_OUTPUT})."
    )
    parser.add_argument("--show", action="store_true", help="Display the figure after saving it.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = plot_wua(output=args.output, show=args.show)
    print(f"Saved figure to: {output}")


if __name__ == "__main__":
    main()
