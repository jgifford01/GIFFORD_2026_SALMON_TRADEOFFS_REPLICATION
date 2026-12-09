"""Figure 4."""

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, SymLogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from analysis.s4_1_policies import CENTRAL_WTP_LABEL, DECISION_WEEKS, WTP_CASES
from model.ag_opportunity_cost import diversion_bound_lookup_dict
from analysis.s4_2_marginal_values import (
    SUPPLY_DATES,
    build_agricultural_supply_surface,
    estimate_partial_surface,
    save_partial_surface,
)
from model.derivatives import DEFAULT_ZONES
from model.network import mifr_lookup
from figures.style import (
    BASE_DATE,
    ORCHARD_CURTAILMENT_START,
    add_group_bracket,
    add_per_af_colorbar_ticks,
    af_to_cfs_week,
    cfs_week_to_af,
    date_ticks_for_weeks,
    diversion_label,
    parse_csv_list,
)
from figures.style import FONT, apply_font_style

apply_font_style()


# Supply-surface panel helpers

# Evaluation-grid spacing for the analytical marginal supply curve.
GRID_STEP = 0.05

SUPPLY_LINTHRESH = 1_000.0

DATE_LABELS = SUPPLY_DATES[:-1]


def color_scale(df: pd.DataFrame, value_col: str, *, linthresh=SUPPLY_LINTHRESH):
    values = pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]

    if not values.size:
        raise ValueError("No finite marginal opportunity costs to plot.")
    vmin = min(0.0, float(values.min()))
    vmax = max(0.0, float(values.max()))
    if vmin == vmax:
        vmax = 1.0
    return SymLogNorm(linthresh=linthresh, vmin=vmin, vmax=vmax, base=10, clip=False)


def draw_supply_panel(ax, df, zone, value_col, cmap, norm, *, show_stages, show_dates, tick_size=10):
    """Draw one diversion's supply surface on an existing axis."""
    pivot = df.loc[df["zone"] == zone].pivot_table(
        index="augmentation_released", columns="date", values=value_col, aggfunc="mean"
    )
    if pivot.empty:
        ax.set_axis_off()
        return None, None

    # Keep the same date positions even when a diversion has no surface for a date.
    pivot = pivot.sort_index().reindex(columns=DATE_LABELS)
    y_edges = pivot.index.to_numpy(dtype=float)
    y_max = y_edges[-1]
    centers = (y_edges[:-1] + y_edges[1:]) / 2
    values = np.full((len(centers), len(DATE_LABELS)), np.nan)
    for j, weekly_values in enumerate(pivot.to_numpy(dtype=float).T):
        valid = np.isfinite(weekly_values)
        if valid.any():
            values[:, j] = np.interp(centers, y_edges[valid], weekly_values[valid], left=np.nan, right=np.nan)

    # One rasterized mesh avoids PDF seams between separately drawn weekly strips.
    x_edges = np.arange(len(DATE_LABELS) + 1) - 0.5
    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        np.ma.masked_invalid(values),
        cmap=cmap,
        norm=norm,
        shading="flat",
        linewidth=0,
        antialiased=False,
        rasterized=True,
    )
    ax.set(xlim=(-0.5, len(DATE_LABELS) - 0.5), ylim=(0, y_max * 1.03))
    ax.tick_params(axis="y", labelsize=tick_size)

    secondary = ax.secondary_yaxis("right", functions=(cfs_week_to_af, af_to_cfs_week))
    secondary.tick_params(
        axis="y", which="major", right=True, direction="out", labelsize=tick_size, length=3.5, width=0.8
    )
    positions = np.arange(len(DATE_LABELS))
    days_from_start = (pd.to_datetime(list(DATE_LABELS)) - ORCHARD_CURTAILMENT_START).days
    stage_x = np.interp(0, days_from_start, positions)
    ax.axvline(stage_x, color="black", linestyle="--", linewidth=1)
    if show_stages:
        gap = 0.45  # same distance (in weeks) on both sides of the line
        for x, stage, align in ((stage_x - gap, "I", "right"), (stage_x + gap, "II", "left")):
            ax.text(
                x,
                0.88,
                stage,
                ha=align,
                va="center",
                transform=ax.get_xaxis_transform(),
                fontsize=tick_size,
                bbox=dict(facecolor="white", edgecolor="none", pad=1),
            )

    ax.set_xticks(positions[::4], [date[5:] for date in DATE_LABELS[::4]], rotation=45, ha="right", fontsize=tick_size)
    ax.set_xticks(positions[::2], minor=True)
    ax.tick_params(axis="x", labelbottom=show_dates)
    if show_dates:
        ax.set_xlabel("Date")
    return mesh, secondary


# Defaults

from paths import DIAGNOSTICS, FIGURES, INPUTS, WTP_DIR  # noqa: E402

DATA_DIR = DIAGNOSTICS / "partial"
PLOT_DIR = FIGURES
IRR_DEMAND_PATH = INPUTS / "irr_demand.csv"
ZONES = DEFAULT_ZONES
ZONE_IRR_COLUMNS = {"DI1": "Icicle", "DP": "Peshastin", "DH": "Highline"}
MIN_WEEK = None
MAX_WEEK = None
MIN_VOLUME = None
MAX_VOLUME = 5000.0
COLOR_SCALE = "symlog"  # "symlog" or "linear"
COLOR_LINTHRESH = 1e-2  # symlog only: linear below this value (N* / cfs-week)
COLOR_LINSCALE = 1.0  # symlog only: color range given to the linear part, in decades
SIGNIFICANT_ABS_FLOOR = 1e-12
FIGSIZE_SCENARIO_BY_ZONE = (7.5, 5.85)
FIGSIZE_BY_ZONE = (6.4, 6.2)
PANEL_TITLE_FONTSIZE = FONT["panel_title"]
FIG5_WIDTH = 7.67  # inches before the tight crop; the saved PDF is 7.5 in, the common printed width
TICK_FONTSIZE = FONT["tick_label"]
LABEL_FONTSIZE = FONT["axis_label"]
CBAR_FONTSIZE = FONT["colorbar_label"]
LOG_VOLUME_AXIS = True


def week_to_doy(week):
    return min(365, max(1, 1 + 7 * (int(week) - 1)))


def color_norm(values, vmin=None, vmax=None, symmetric=False):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        if symmetric:
            return TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0)
        return Normalize(vmin=0.0, vmax=1.0)

    if symmetric:
        scale_values = np.abs(finite[np.abs(finite) > SIGNIFICANT_ABS_FLOOR])
        if scale_values.size == 0:
            scale = 1.0
        elif vmax is not None:
            scale = abs(float(vmax))
        else:
            scale = float(scale_values.max())
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        return TwoSlopeNorm(vcenter=0.0, vmin=-scale, vmax=scale)

    if vmin is None:
        if np.nanmin(finite) < -SIGNIFICANT_ABS_FLOOR:
            vmin = float(finite.min())
        else:
            vmin = 0.0
    else:
        vmin = float(vmin)

    if vmax is None:
        vmax = float(finite.max())
    else:
        vmax = float(vmax)

    if not np.isfinite(vmin):
        vmin = float(np.nanmin(finite))
    if not np.isfinite(vmax):
        vmax = float(np.nanmax(finite))
    if not np.isfinite(vmin):
        vmin = 0.0
    if not np.isfinite(vmax) or vmax <= vmin:
        vmax = vmin + 1.0
    if COLOR_SCALE == "symlog" and vmax > COLOR_LINTHRESH:
        return SymLogNorm(linthresh=COLOR_LINTHRESH, linscale=COLOR_LINSCALE, vmin=vmin, vmax=vmax, base=10)
    return Normalize(vmin=vmin, vmax=vmax)


def value_summary(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return "No finite values"
    return (
        f"min={np.nanmin(finite):.3g}, "
        f"max={np.nanmax(finite):.3g}, "
        f"nonzero={(np.abs(finite) > SIGNIFICANT_ABS_FLOOR).sum():,}/{finite.size:,}"
    )


def infer_pair_tags(data_tag):
    if "_medoid_" in data_tag:
        return data_tag, data_tag.replace("_medoid_", "_drought_")
    if "_drought_" in data_tag:
        return data_tag.replace("_drought_", "_medoid_"), data_tag
    if data_tag.endswith("_medoid"):
        return data_tag, data_tag[: -len("_medoid")] + "_drought"
    if data_tag.endswith("_drought"):
        return data_tag[: -len("_drought")] + "_medoid", data_tag
    return None, None


def prepare_surface(df, source="surface", min_week=None, max_week=None, min_volume=None, max_volume=None):
    needed = {"zone", "week", "augmentation", "partial_derivative"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{source} is missing columns: {sorted(missing)}")

    df = df.copy()
    df["zone"] = df["zone"].astype(str)
    df["week"] = pd.to_numeric(df["week"], errors="coerce").astype(int)
    df["augmentation"] = pd.to_numeric(df["augmentation"], errors="coerce")
    df["partial_derivative"] = pd.to_numeric(df["partial_derivative"], errors="coerce")

    if min_week is not None:
        df = df[df["week"] >= int(min_week)]
    if max_week is not None:
        df = df[df["week"] <= int(max_week)]
    if min_volume is not None:
        df = df[df["augmentation"] >= float(min_volume)]
    if max_volume is not None:
        df = df[df["augmentation"] <= float(max_volume)]

    df = df.reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No data left in {source} after applying filters.")
    return df


def load_surface(path, **filters):
    return prepare_surface(pd.read_csv(path), source=path, **filters)


def load_irr_demand(path):
    path = Path(path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    needed = {"DATE", *ZONE_IRR_COLUMNS.values()}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    df = df.copy()
    df["DATE"] = pd.to_datetime(df["DATE"], format="%d-%b", errors="coerce")
    df["DOY"] = df["DATE"].dt.dayofyear
    df = df.dropna(subset=["DOY"]).sort_values("DOY").reset_index(drop=True)
    for col in ZONE_IRR_COLUMNS.values():
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df




def irr_demand_for_weeks(irr_df, zone, weeks):
    if irr_df is None or zone not in ZONE_IRR_COLUMNS:
        return None

    col = ZONE_IRR_COLUMNS[zone]
    doys = irr_df["DOY"].to_numpy(dtype=float)
    values = irr_df[col].to_numpy(dtype=float)
    out = []
    for week in weeks:
        doy = float(week_to_doy(week))
        idx = int(np.nanargmin(np.abs(doys - doy)))
        out.append(float(values[idx]))
    return np.asarray(out, dtype=float)


def mifr_augmentation_for_panel(show, df, zone, weeks):
    """Augmentation needed to lift Ag-max flow below the diversion to the model's MIFR."""
    if not show or zone not in DEFAULT_ZONES or "agmax_zone_flow" not in df.columns:
        return None

    zone_rows = df[df["zone"] == zone].copy()
    status_rows = zone_rows[np.isclose(zone_rows["augmentation"].to_numpy(dtype=float), 0.0)]
    if status_rows.empty:
        status_rows = zone_rows
    agmax = status_rows[["week", "agmax_zone_flow"]].drop_duplicates("week").set_index("week")["agmax_zone_flow"]

    out = []
    for week in weeks:
        target = float(mifr_lookup(week_to_doy(week))[zone])
        base_flow = float(agmax.get(int(week), np.nan))
        out.append(max(target - base_flow, 0.0) if np.isfinite(base_flow) else np.nan)
    return np.asarray(out, dtype=float)


def finite_summary(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return "none"
    return f"min={np.nanmin(values):.3g}, max={np.nanmax(values):.3g}"


NEGLIGIBLE_PANEL_SHARE = 0.01  # panels peaking below 1% of the hydrograph's largest marginal benefit


def negligible_gain_boundary(df, zone, weeks, slope_tol=SIGNIFICANT_ABS_FLOOR):
    out = []
    df_zone = df[df["zone"] == zone].copy()
    if df_zone.empty:
        return None

    for week in weeks:
        curve = df_zone[df_zone["week"] == int(week)].sort_values("augmentation")
        if curve.empty:
            out.append(np.nan)
            continue

        aug = curve["augmentation"].to_numpy(dtype=float)
        mb = curve["partial_derivative"].to_numpy(dtype=float)
        positive_idx = np.where(np.isfinite(mb) & (mb > slope_tol))[0]
        if positive_idx.size == 0:
            out.append(0.0)
            continue

        last_positive = int(positive_idx[-1])
        after = np.where(np.isfinite(mb[last_positive + 1 :]) & (mb[last_positive + 1 :] <= slope_tol))[0]
        if after.size == 0:
            out.append(np.nan)
            continue

        out.append(float(aug[last_positive + 1 + int(after[0])]))
    return np.asarray(out, dtype=float)


def pivot_panel(df, zone, weeks, volumes):
    df_zone = df[df["zone"] == zone].copy()
    if df_zone.empty:
        return None
    pivot = df_zone.pivot_table(index="augmentation", columns="week", values="partial_derivative", aggfunc="mean")
    pivot = pivot.sort_index().reindex(index=volumes, columns=weeks)
    return pivot


def centers_to_edges(values, lower_bound=0.0):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("Cannot build edges for an empty coordinate vector.")
    if values.size == 1:
        width = max(abs(values[0]) * 0.1, 1.0)
        return np.array([max(lower_bound, values[0] - width), values[0] + width], dtype=float)

    midpoints = 0.5 * (values[:-1] + values[1:])
    first = max(float(lower_bound), float(values[0] - (midpoints[0] - values[0])))
    last = float(values[-1] + (values[-1] - midpoints[-1]))
    return np.concatenate([[first], midpoints, [last]]).astype(float)


VOLUME_LINTHRESH = 10.0  # symlog augmentation axis: linear below 10^1 cfs-week


def volume_linthresh(volumes):
    return VOLUME_LINTHRESH


def volume_ticks(ymax, linthresh):
    ymax = float(ymax)
    linthresh = float(linthresh)
    candidates = [
        0.0,
        linthresh,
        2.0 * linthresh,
        5.0 * linthresh,
        10.0 * linthresh,
        25.0 * linthresh,
        50.0 * linthresh,
        100.0 * linthresh,
        250.0 * linthresh,
        500.0 * linthresh,
        1000.0 * linthresh,
        2500.0 * linthresh,
        5000.0 * linthresh,
    ]
    ticks = []
    for tick in candidates:
        if tick <= ymax + 1e-9 and not any(np.isclose(tick, seen) for seen in ticks):
            ticks.append(float(tick))
    if ymax > 0 and not any(np.isclose(ymax, tick) for tick in ticks):
        ticks.append(ymax)
    return ticks


def volume_tick_label(value, _pos):
    value = float(value)
    if abs(value) < 1e-9:
        return "0"
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value)):,}"
    return f"{value:g}"


def configure_volume_axis(ax, ymax, linear_threshold, use_log):
    ax.yaxis.set_major_formatter(FuncFormatter(volume_tick_label))
    if use_log:
        ax.set_yscale("symlog", linthresh=linear_threshold, linscale=0.6, base=10)
        ax.set_yticks(volume_ticks(ymax, linear_threshold))
    ax.set_ylim(0.0, ymax)


def configure_acre_foot_axis(secax, ymax, linear_threshold, use_log, tick_size):
    if use_log:
        # Convert the threshold as well as the values so both axes use the same scale.
        threshold_af = cfs_week_to_af(linear_threshold)
        secax.set_yscale("symlog", linthresh=threshold_af, linscale=0.6, base=10)
        first_decade = np.ceil(np.log10(threshold_af))
        last_decade = np.floor(np.log10(cfs_week_to_af(ymax)))
        decades = 10.0 ** np.arange(first_decade, last_decade + 1)
        secax.yaxis.set_major_locator(FixedLocator([0.0, *decades]))
        secax.yaxis.set_minor_locator(NullLocator())
        secax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _pos: "0" if v == 0 else rf"$10^{{{int(round(np.log10(v)))}}}$")
        )
    else:
        secax.yaxis.set_major_formatter(FuncFormatter(volume_tick_label))
    secax.tick_params(axis="y", which="major", right=True, direction="out", labelsize=tick_size, length=3.5, width=0.8)


def load_weekly_wmax(weeks):
    """Load the saved W-max allocations on the benefit heatmap's weekly grid."""
    wtp = WTP_CASES[CENTRAL_WTP_LABEL]
    allocations = {}
    for hydrograph in ("medoid", "drought"):
        path = WTP_DIR / f"season_weekly_wmax_{hydrograph}_{CENTRAL_WTP_LABEL}_{wtp:.2f}.csv"
        allocations[hydrograph] = pd.read_csv(path).set_index("week").loc[weeks]
    return allocations


WMAX_COLOR = "white"
MIFR_OVERLAY_COLOR = "#e24a33"
LEGEND_COLOR = "#303030"
POLICY_STYLES = {"mifr": {"linestyle": "-", "linewidth": 1.3}, "wmax": {"linestyle": "-", "linewidth": 1.55}}


def policy_style(policy, hydrograph):
    style = POLICY_STYLES[policy]
    if hydrograph == "drought":
        return {**style, "linestyle": "--"}
    return style


parser = argparse.ArgumentParser(description="Plot first-partial heatmaps over augmentation volume.")
parser.add_argument(
    "--surface",
    default=None,
    help="Optional precomputed surface CSV. By default the analytical surface is computed in memory.",
)
parser.add_argument("--output-dir", default=str(PLOT_DIR), help="Output directory.")
parser.add_argument("--outfile", default=None, help="Output filename.")
parser.add_argument("--save-data", action="store_true", help="Also save computed analytical surfaces as CSV.")
parser.add_argument("--data-output-dir", default=str(DATA_DIR), help="Directory used only with --save-data.")
parser.add_argument("--volume-step", type=float, default=1.0, help="Analytical surface grid spacing in cfs-week.")
parser.add_argument("--drought", action="store_true", help="Use drought rather than medoid when plotting one scenario.")
parser.add_argument("--min-week", type=int, default=MIN_WEEK, help="Minimum week to plot.")
parser.add_argument("--max-week", type=int, default=MAX_WEEK, help="Maximum week to plot.")
parser.add_argument("--min-volume", type=float, default=MIN_VOLUME, help="Minimum augmentation to plot.")
parser.add_argument("--max-volume", type=float, default=MAX_VOLUME, help="Maximum augmentation to plot.")
parser.add_argument("--zones", default=None, help="Comma-separated zones to plot. Defaults to DI1,DP,DH.")
parser.add_argument("--irr-demand", default=str(IRR_DEMAND_PATH), help="IRR demand CSV used for red dashed overlay.")
parser.add_argument("--no-irr-demand", action="store_true", help="Do not draw the IRR demand overlay.")
parser.add_argument("--no-mifr", action="store_true", help="Do not draw the MIFR overlay.")
parser.add_argument(
    "--no-internal-mifr", action="store_true", help="Do not draw the negligible marginal gain boundary."
)
parser.add_argument("--benefits-only", action="store_true", help="Omit the supply column and retain original units.")
parser.add_argument("--single-scenario", action="store_true", help="Plot only one scenario (medoid unless --drought).")
parser.add_argument("--symmetric", action="store_true", help="Center the color scale symmetrically on zero.")
parser.add_argument(
    "--linear-volume-axis", action="store_true", help="Use a linear augmentation axis instead of symlog."
)
parser.add_argument("--vmin", type=float, default=None, help="Manual color lower limit.")
parser.add_argument("--vmax", type=float, default=None, help="Manual color upper limit.")
parser.add_argument("--cmap", default=None, help="Matplotlib colormap. Default viridis.")
args = parser.parse_args()


PLOT_DIR = Path(args.output_dir)
PLOT_DIR.mkdir(parents=True, exist_ok=True)
cmap = args.cmap or "viridis"
zones = tuple(parse_csv_list(args.zones)) if args.zones else ZONES
irr_demand = None if args.no_irr_demand else load_irr_demand(args.irr_demand)
mifr = not args.no_mifr

scenario_surfaces = []
if args.surface:
    surface_path = Path(args.surface)
    data_tag = surface_path.stem.removeprefix("partial_surface_")
    paired_data_tags = [data_tag]
    if not args.single_scenario:
        medoid_tag, drought_tag = infer_pair_tags(data_tag)
        if medoid_tag is not None:
            paired_data_tags = [medoid_tag, drought_tag]

    for scenario_tag in paired_data_tags:
        path = surface_path.parent / f"partial_surface_{scenario_tag}.csv"
        if len(paired_data_tags) == 1 and not path.exists():
            path = surface_path
        if not path.exists():
            raise FileNotFoundError(f"Missing paired partial surface file: {path}")
        df = load_surface(
            path, min_week=args.min_week, max_week=args.max_week, min_volume=args.min_volume, max_volume=args.max_volume
        )
        hydrograph = str(df["hydrograph"].iloc[0]).lower() if "hydrograph" in df else scenario_tag
        label = (
            r"Medoid ($y^*$)"
            if hydrograph == "medoid"
            else r"Drought ($\underset{\_\_}{y}$)" if hydrograph == "drought" else hydrograph.title()
        )
        scenario_surfaces.append((label, df, path))
    plot_tag = data_tag.replace("by_zone_", "", 1)
    if len(paired_data_tags) == 2:
        plot_tag = plot_tag.replace("_medoid_", "_medoid_drought_")
else:
    selected_weeks = [
        int(week)
        for week in DECISION_WEEKS
        if (args.min_week is None or int(week) >= args.min_week)
        and (args.max_week is None or int(week) <= args.max_week)
    ]
    if not selected_weeks:
        raise ValueError("No decision weeks remain after applying the week filter.")
    scenarios = (bool(args.drought),) if args.single_scenario else (False, True)
    for drought in scenarios:
        df = estimate_partial_surface(
            WTP=1.0,
            wtp_label="abundance",
            drought=drought,
            weeks=selected_weeks,
            zones=zones,
            volume_max=float(args.max_volume),
            volume_step=float(args.volume_step),
        )
        path = save_partial_surface(df, args.data_output_dir) if args.save_data else "computed in memory"
        df = prepare_surface(df, source="analytical surface", min_volume=args.min_volume, max_volume=args.max_volume)
        label = r"Drought ($\underset{\_\_}{y}$)" if drought else r"Medoid ($y^*$)"
        scenario_surfaces.append((label, df, path))
    plot_tag = (
        "abundance_drought_agmax_analytic"
        if args.single_scenario and args.drought
        else ("abundance_medoid_agmax_analytic" if args.single_scenario else "abundance_medoid_drought_agmax_analytic")
    )

if args.min_week is not None or args.max_week is not None:
    plot_tag = f"{plot_tag}_weeks"
if args.min_volume is not None or args.max_volume is not None:
    plot_tag = f"{plot_tag}_volume"

common_weeks = sorted(set.intersection(*(set(df["week"].astype(int)) for _, df, _ in scenario_surfaces)))
if not common_weeks:
    raise ValueError("No common weeks across requested scenario surfaces.")

volume_sets = [set(np.round(df["augmentation"].dropna().to_numpy(dtype=float), 10)) for _, df, _ in scenario_surfaces]
plot_volumes = sorted(set.union(*volume_sets))
if not plot_volumes:
    raise ValueError("No augmentation volumes across requested scenario surfaces.")
plot_volumes = np.asarray(plot_volumes, dtype=float)
y_axis_max = float(args.max_volume) if args.max_volume is not None else float(np.nanmax(plot_volumes))

plot_zones = [zone for zone in zones if any((df["zone"] == zone).any() for _, df, _ in scenario_surfaces)]
if not plot_zones:
    raise ValueError("No requested zones are present in the surface data.")

combined_values = []
for _, df, _ in scenario_surfaces:
    mask = df["zone"].isin(plot_zones) & df["week"].isin(common_weeks)
    combined_values.append(df.loc[mask, "partial_derivative"].to_numpy(dtype=float))
combined = np.concatenate(combined_values)
include_supply = (
    not args.benefits_only
    and not args.surface
    and len(scenario_surfaces) == 2
    and common_weeks == list(DECISION_WEEKS)
    and args.vmin is None
    and args.vmax is None
    and not args.symmetric
)
n_scenarios = len(scenario_surfaces)
left, right = (0.11, 0.90) if include_supply else (0.15 if n_scenarios > 1 else 0.16, 0.88)
wspace = 0.12
benefit_scale = 1.0
if include_supply:
    wmax = load_weekly_wmax(common_weeks)
    bounds = pd.DataFrame([diversion_bound_lookup_dict(week_to_doy(week)) for week in common_weeks], index=common_weeks)
    supply_days = (pd.to_datetime(list(DATE_LABELS)) - BASE_DATE).days.to_numpy(dtype=float)
    supply_x = np.interp(
        7 * (np.asarray(common_weeks) - 1),
        np.r_[supply_days[0] - 3.5, supply_days, supply_days[-1] + 3.5],
        np.r_[-0.5, np.arange(len(supply_days)), len(supply_days) - 0.5],
    )
    benefit_scale = float(WTP_CASES[CENTRAL_WTP_LABEL])
    supply = build_agricultural_supply_surface(dates=DATE_LABELS, zones=plot_zones, grid_step=GRID_STEP)
    shared_values = np.concatenate([benefit_scale * combined, supply["supply_cost"].to_numpy(dtype=float)])
    norm = color_scale(pd.DataFrame({"value": shared_values}), "value", linthresh=100.0)
    cmap = plt.get_cmap(cmap).copy()
    cmap.set_bad(alpha=0)
    panel_width = FIGSIZE_SCENARIO_BY_ZONE[0] * (0.88 - 0.15) / (2 + wspace)
    figsize = (FIG5_WIDTH, 6.0)
else:
    norm = color_norm(combined, vmin=args.vmin, vmax=args.vmax, symmetric=args.symmetric)
    figsize = FIGSIZE_SCENARIO_BY_ZONE if n_scenarios > 1 else FIGSIZE_BY_ZONE

tick_size = TICK_FONTSIZE
title_size = PANEL_TITLE_FONTSIZE
overlay_color = WMAX_COLOR if include_supply else "red"
legend_color = LEGEND_COLOR if include_supply else overlay_color
fig, axes = plt.subplots(
    len(plot_zones),
    n_scenarios + int(include_supply),
    figsize=figsize,
    sharex=not include_supply,
    sharey=True,
    squeeze=False,
)

meshes = []
x_edges = np.arange(-0.5, len(common_weeks) + 0.5, 1.0)
y_edges = centers_to_edges(plot_volumes, lower_bound=0.0)
use_log_volume_axis = LOG_VOLUME_AXIS and not args.linear_volume_axis
linthresh = 1.0 if include_supply else volume_linthresh(plot_volumes)
tick_labels, tick_positions = date_ticks_for_weeks(common_weeks, SUPPLY_DATES[:-1:4])
_, minor_tick_positions = date_ticks_for_weeks(common_weeks, SUPPLY_DATES[:-1:2])

for row_idx, zone in enumerate(plot_zones):
    for col_idx, (scenario_label, df, _path) in enumerate(scenario_surfaces):
        ax = axes[row_idx, col_idx]
        hydrograph = str(df["hydrograph"].iloc[0]).lower() if include_supply else None
        pivot = pivot_panel(df, zone=zone, weeks=common_weeks, volumes=plot_volumes)
        if pivot is None:
            ax.axis("off")
            continue

        Z = np.ma.masked_invalid(benefit_scale * pivot.to_numpy(dtype=float))
        mesh = ax.pcolormesh(x_edges, y_edges, Z, cmap=cmap, norm=norm, shading="flat", rasterized=True)
        meshes.append(mesh)

        demand_y = irr_demand_for_weeks(irr_demand, zone=zone, weeks=common_weeks)
        if demand_y is not None and np.isfinite(demand_y).any():
            ax.plot(
                np.arange(len(common_weeks), dtype=float),
                demand_y,
                color="white" if include_supply else overlay_color,
                linestyle=":",
                linewidth=1.2,
                alpha=0.95,
                label="Full irrigation duty",
                zorder=20,
            )

        mifr_y = mifr_augmentation_for_panel(mifr, df=df, zone=zone, weeks=common_weeks)
        if mifr_y is not None and np.isfinite(mifr_y).any():
            mifr_style = policy_style("mifr", hydrograph) if include_supply else {"linestyle": "-.", "linewidth": 1.5}
            ax.plot(
                np.arange(len(common_weeks), dtype=float),
                mifr_y,
                color=MIFR_OVERLAY_COLOR if include_supply else overlay_color,
                alpha=0.95,
                label="MIFR shortfall",
                zorder=21,
                **mifr_style,
            )

        # Skip panels whose marginal benefits are negligible throughout (e.g. Highline), where
        # tiny nonzero values would make the boundary jump between zero and the curve's end.
        zone_peak = df.loc[df["zone"] == zone, "partial_derivative"].max()
        negligible_panel = not zone_peak > NEGLIGIBLE_PANEL_SHARE * df["partial_derivative"].max()
        internal_y = (
            None
            if args.no_internal_mifr or negligible_panel
            else negligible_gain_boundary(df=df, zone=zone, weeks=common_weeks)
        )
        if internal_y is not None and np.isfinite(internal_y).any():
            ax.plot(
                np.arange(len(common_weeks), dtype=float),
                internal_y,
                color="white" if include_supply else overlay_color,
                linestyle="-." if include_supply else "-",
                linewidth=1.3 if include_supply else 1.5,
                label="Negligible marginal gain",
                zorder=22,
            )

        if include_supply:
            weekly_wmax = wmax[hydrograph][f"augmentation_{zone}"]
            ax.plot(
                np.arange(len(common_weeks)),
                weekly_wmax,
                color=WMAX_COLOR,
                zorder=23,
                **policy_style("wmax", hydrograph),
            )

        ax.set_xlim(x_edges[0], x_edges[-1])
        configure_volume_axis(ax, y_axis_max, linthresh, use_log_volume_axis)
        if not include_supply and col_idx == n_scenarios - 1:
            secax = ax.secondary_yaxis("right", functions=(cfs_week_to_af, af_to_cfs_week))
            configure_acre_foot_axis(secax, y_axis_max, linthresh, use_log_volume_axis, tick_size)
            if zone == "DP":
                secax.set_ylabel("Augmentation volume (acre-feet)", fontsize=LABEL_FONTSIZE)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=tick_size)
        ax.set_xticks(minor_tick_positions, minor=True)
        ax.tick_params(axis="x", which="minor", length=2)
        ax.tick_params(axis="x", labelbottom=row_idx == len(plot_zones) - 1)
        ax.tick_params(axis="y", labelleft=col_idx == 0, labelsize=tick_size)
        if row_idx == 0:
            ax.set_title(scenario_label, fontsize=title_size)
        if row_idx == len(plot_zones) - 1 and not include_supply:
            ax.set_xlabel("Date", fontsize=LABEL_FONTSIZE)
        if col_idx == 0:
            if zone == "DP":
                volume_name = "Water volume" if include_supply else "Augmentation volume"
                ax.set_ylabel(f"{volume_name} (cfs-week)\n{zone}", fontsize=LABEL_FONTSIZE)
            else:
                ax.set_ylabel(diversion_label(zone), fontsize=LABEL_FONTSIZE)

    if include_supply:
        ax = axes[row_idx, -1]
        _, secondary = draw_supply_panel(
            ax,
            supply,
            zone,
            "supply_cost",
            cmap,
            norm,
            show_stages=row_idx == 0,
            show_dates=row_idx == len(plot_zones) - 1,
            tick_size=tick_size,
        )
        ax.set_xlabel("")
        for _, df, _ in scenario_surfaces:
            hydrograph = str(df["hydrograph"].iloc[0]).lower()
            shortfall = mifr_augmentation_for_panel(mifr, df=df, zone=zone, weeks=common_weeks)
            if shortfall is not None:
                ax.plot(supply_x, shortfall, color=MIFR_OVERLAY_COLOR, zorder=8, **policy_style("mifr", hydrograph))
        for hydrograph, weekly in wmax.items():
            curtailed = (bounds[zone] - weekly[f"actual_diversion_{zone}"]).clip(lower=0.0)
            ax.plot(supply_x, curtailed, color=WMAX_COLOR, zorder=8, **policy_style("wmax", hydrograph))
        configure_volume_axis(ax, y_axis_max, linthresh, use_log_volume_axis)
        ax.tick_params(axis="y", labelleft=False)
        if secondary is not None:
            configure_acre_foot_axis(secondary, y_axis_max, linthresh, use_log_volume_axis, tick_size)
            if zone == "DP":
                secondary.set_ylabel("Water volume (acre-feet)", fontsize=LABEL_FONTSIZE)
        if row_idx == 0:
            ax.set_title(r"$y^*$/$\underset{\_\_}{y}$", fontsize=title_size)

if not meshes:
    raise ValueError("No panels were plotted.")

fig.subplots_adjust(
    left=left,
    right=right,
    bottom=0.29 if include_supply else 0.33,
    top=0.86 if include_supply else 0.94,
    wspace=wspace,
    hspace=0.12 if include_supply else 0.08,
)
if include_supply:
    fig.text((left + right) / 2, 0.195, "Date", ha="center", va="center", fontsize=LABEL_FONTSIZE)
    fig.canvas.draw()
    to_figure = fig.transFigure.inverted()
    title_boxes = [ax.title.get_window_extent().transformed(to_figure) for ax in axes[0]]
    title_gap = min(box.y0 for box in title_boxes) - axes[0, 0].get_position().y1
    bracket_y = max(box.y1 for box in title_boxes) + title_gap
    add_group_bracket(fig, axes[0, :n_scenarios], "Ecological benefits", y=bracket_y)
    add_group_bracket(fig, axes[0, n_scenarios:], "Opportunity costs", y=bracket_y)

cax = fig.add_axes([0.27, 0.055, 0.48, 0.020] if include_supply else [0.25, 0.11, 0.50, 0.023])
cbar = fig.colorbar(meshes[0], cax=cax, orientation="horizontal")
is_abundance = not include_supply and "abundance" in plot_tag.lower()
if not include_supply:
    cbar.set_label("Marginal biological product" if is_abundance else "First partial", fontsize=CBAR_FONTSIZE)
if isinstance(norm, SymLogNorm):
    cbar.set_ticks(
        [
            tick
            for tick in cbar.get_ticks()
            if norm.vmin <= tick <= norm.vmax and (tick == 0 or abs(tick) >= norm.linthresh)
        ]
    )
    cbar.ax.minorticks_off()
cbar.ax.tick_params(axis="x", bottom=True, direction="out", labelsize=TICK_FONTSIZE, length=3.5, width=0.8)
per_af_units = r"$N^*$/AF" if is_abundance else "$/AF"
per_cfs_week_units = r"$N^*$/cfs-week" if is_abundance else "$/cfs-week"
add_per_af_colorbar_ticks(
    cax, norm, per_af_units, first_decade=1 if include_supply else -3, tick_height=0.33, fontsize=TICK_FONTSIZE
)
cax.text(1.015, -0.35, per_cfs_week_units, transform=cax.transAxes, va="top", fontsize=TICK_FONTSIZE)

legend_handles = []
if not args.no_irr_demand:
    legend_handles.append(
        Line2D([0], [0], color=legend_color, linestyle=":", linewidth=1.2, label="Full irrigation duty")
    )
if not include_supply and not args.no_mifr:
    legend_handles.append(Line2D([0], [0], color=legend_color, label="MIFR", linestyle="-.", linewidth=1.5))
if not include_supply and not args.no_internal_mifr:
    legend_handles.append(Line2D([0], [0], color=legend_color, linestyle="-", linewidth=1.5, label="N-max"))
if include_supply and not args.no_internal_mifr:
    legend_handles.append(
        Line2D([0], [0], color=legend_color, linestyle="-.", linewidth=1.3, label="Zero marginal benefit")
    )
if include_supply:
    for policy, label, color in (("mifr", "WAC 173-545", MIFR_OVERLAY_COLOR), ("wmax", "W-max", LEGEND_COLOR)):
        if policy == "mifr" and args.no_mifr:
            continue
        for hydrograph, symbol in (("medoid", r"$y^*$"), ("drought", r"$\underset{\_\_}{y}$")):
            legend_handles.append(
                Line2D([], [], color=color, label=f"{label} ({symbol})", **policy_style(policy, hydrograph))
            )
if legend_handles:
    fig.legend(
        handles=legend_handles,
        loc="center",
        ncol=(len(legend_handles) + 1) // 2 if include_supply else len(legend_handles),
        frameon=False,
        fontsize=FONT["legend_entry"],
        bbox_to_anchor=(0.50, 0.150 if include_supply else 0.18),
    )

outpath = PLOT_DIR / (args.outfile or "figure_4_marginal_benefits_costs.pdf")
fig.savefig(outpath, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Saved figure to: {outpath}")
print(f"LaTeX caption title: First partials: {plot_tag.replace('_', ' ')}")
for scenario_label, df, path in scenario_surfaces:
    for zone in plot_zones:
        vals = df.loc[df["zone"] == zone, "partial_derivative"].to_numpy(dtype=float)
        print(f"{scenario_label} {zone}: {value_summary(vals)}")
        mifr_y = mifr_augmentation_for_panel(mifr, df=df, zone=zone, weeks=common_weeks)
        if mifr_y is not None:
            print(f"{scenario_label} {zone} MIFR shortfall: {finite_summary(mifr_y)}")
    print(f"{scenario_label} source: {path}")
