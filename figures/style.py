"""Shared helpers for the figure scripts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from model.settings import AF_PER_CFS_WEEK  # noqa: F401  figure scripts import it from here

BASE_DATE = pd.Timestamp("2025-01-01")
ORCHARD_CURTAILMENT_START = pd.Timestamp("2025-05-28")
BRACKET_CAP = 0.018

# Type size (pt) for each kind of text: 10 pt, the manuscript's caption size (\footnotesize
# in a 12 pt document). Only the map text in the network schematic (figures/fig02_network.py)
# is smaller.
FONT = {
    "group_label": 10,  # labels on brackets spanning panels (river names, benefit/cost groups)
    "panel_title": 10,  # one per panel
    "axis_label": 10,  # x, y and secondary-axis labels
    "tick_label": 10,  # axis tick labels, including category names on axes
    "colorbar_label": 10,
    "colorbar_tick": 10,  # including the matching $/AF scale
    "legend_entry": 10,
    "legend_title": 10,
    "annotation": 10,  # text inside panels (stage labels, period markers)
    "map_label": 10,  # node IDs on the marginal-value map
}


def apply_font_style():
    """Set matplotlib defaults to the style guide so unstated sizes follow it."""
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.size": FONT["annotation"],
            "axes.titlesize": FONT["panel_title"],
            "axes.labelsize": FONT["axis_label"],
            "xtick.labelsize": FONT["tick_label"],
            "ytick.labelsize": FONT["tick_label"],
            "legend.fontsize": FONT["legend_entry"],
            "legend.title_fontsize": FONT["legend_title"],
            "figure.titlesize": FONT["group_label"],
        }
    )


def diversion_label(zone: str) -> str:
    """Return the manuscript label for a model diversion ID."""
    return "DI" if zone == "DI1" else zone


def cfs_week_to_af(value):
    return value * AF_PER_CFS_WEEK


def af_to_cfs_week(value):
    return value / AF_PER_CFS_WEEK


def add_group_bracket(fig, grouped_axes, label: str, y: float) -> None:
    """Add a labeled bracket above one or more panels in figure coordinates."""
    from matplotlib.lines import Line2D

    x_left = grouped_axes[0].get_position().x0
    x_right = grouped_axes[-1].get_position().x1
    cap_height = BRACKET_CAP

    fig.add_artist(
        Line2D([x_left, x_right], [y, y], transform=fig.transFigure, color="black", linewidth=1, clip_on=False)
    )
    for x in (x_left, x_right):
        fig.add_artist(
            Line2D([x, x], [y, y - cap_height], transform=fig.transFigure, color="black", linewidth=1, clip_on=False)
        )
    fig.text((x_left + x_right) / 2, y + 0.012, label, ha="center", va="bottom", fontsize=FONT["group_label"])


def add_per_af_colorbar_ticks(
    cax,
    norm,
    units,
    first_decade,
    tick_height=0.22,
    cfs_week_factor=AF_PER_CFS_WEEK,
    decade_step=1,
    fontsize=FONT["colorbar_tick"],
):
    """Label the upper edge in per-acre-foot units at matching color positions."""
    from matplotlib.transforms import blended_transform_factory

    edge = blended_transform_factory(cax.transData, cax.transAxes)
    af_limit = max(abs(norm.vmin), abs(norm.vmax)) / cfs_week_factor
    decades = 10.0 ** np.arange(first_decade, np.floor(np.log10(af_limit)) + 1, decade_step)
    for rate in np.r_[-decades[::-1], 0.0, decades]:
        cost = rate * cfs_week_factor
        if norm.vmin <= cost <= norm.vmax:
            sign = "-" if rate < 0 else ""
            label = "0" if rate == 0 else rf"${sign}10^{{{round(np.log10(abs(rate)))}}}$"
            cax.plot([cost, cost], [1, 1 + tick_height], color="black", linewidth=0.8, transform=edge, clip_on=False)
            cax.text(cost, 1.35, label, transform=edge, ha="center", va="bottom", fontsize=fontsize)
    cax.text(1.015, 1.35, units, transform=cax.transAxes, va="bottom", fontsize=fontsize)


def parse_csv_list(raw) -> list[str]:
    if raw is None or str(raw).strip() == "":
        return []
    return [part.strip() for part in str(raw).split(",") if part.strip()]


def date_ticks_for_weeks(weeks, dates):
    """Map calendar dates to positions within the plotted weekly bins."""
    weeks = sorted(int(week) for week in weeks)
    if not weeks:
        return [], []

    week_edges = [weeks[0] - 0.5, *weeks, weeks[-1] + 0.5]
    positions = [-0.5, *range(len(weeks)), len(weeks) - 0.5]
    labels, ticks = [], []
    for date in pd.to_datetime(list(dates)):
        week = 1.0 + (date - BASE_DATE).days / 7.0
        if week_edges[0] <= week <= week_edges[-1]:
            labels.append(date.strftime("%m-%d"))
            ticks.append(float(np.interp(week, week_edges, positions)))
    return labels, ticks


# Schematic longitude/latitude of every network node, shared by the network maps
# (Figure 2 network schematic and Figure 7 marginal value map).
NODE_LONLAT = {
    "XI": (-120.7966, 47.5326),
    "XW": (-120.7842, 47.5913),
    "XC": (-120.6443, 47.635024),
    "XP": (-120.6500, 47.5330),
    "XM": (-120.52822, 47.5151),
    "DI1": (-120.7566, 47.5426),
    "DI2": (-120.7433, 47.5613),
    # Schematic placements: Snow Creek joins just below DI1; the hatchery outfall
    # sits 9.4 of the 24.2 thousand feet below DI2.
    "XS": (-120.7450, 47.5250),
    "JS": (-120.7553, 47.5445),
    "HI": (-120.7425, 47.5625),
    "S2": (-120.7406, 47.5652),
    "RH": (-120.7381, 47.5685),
    "JW1": (-120.73, 47.5799),
    "JW2-1": (-120.6871, 47.5934),
    "JW2-2": (-120.6443, 47.6024),
    "JW3-1": (-120.5743, 47.5574),
    "DH": (-120.5500, 47.54035),
    "JW3-2": (-120.4758, 47.5225),
    "DP": (-120.6141, 47.5414),
    "DC": (-120.6300, 47.6200),
    "DM": (-120.5050, 47.5150),
    "OUT": (-120.4500, 47.5000),
}
