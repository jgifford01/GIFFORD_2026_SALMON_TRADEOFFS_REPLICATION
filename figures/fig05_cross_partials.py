"""Figure 5."""

from __future__ import annotations

import argparse
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import SymLogNorm

from analysis.s4_1_policies import CENTRAL_WTP_LABEL, DECISION_WEEKS, WTP_CASES
from analysis.s4_3_substitution import build_origin_route, gradient_and_hessian
from model.derivatives import DEFAULT_ZONES, build_directions, season_abundance_derivatives
from paths import FIGURES
from figures.style import AF_PER_CFS_WEEK, BASE_DATE, add_per_af_colorbar_ticks, diversion_label
from figures.style import FONT, apply_font_style

apply_font_style()

FIGSIZE = (7.98, 6.1)  # saved width after the tight crop is 7.5 in, the common printed width
WEEKS = sorted(int(w) for w in DECISION_WEEKS)
HYDROGRAPHS = (("medoid", r"Medoid ($y^*$)"), ("drought", r"Drought ($\underset{\_\_}{y}$)"))
WEEK_PANELS = ("DI1", "DP", "DI1xDP")
PANEL_TITLES = {"DI1": "DI", "DP": "DP", "DI1xDP": r"DI $\times$ DP"}
REACH_ORDER = ["RI1-1", "RI1-2", "RI1-3", "RHC", "RI1-4", "RP", "RW1", "RW2-1", "RW2-2", "RW3-1", "RW3-2", "RW3-3"]
REACH_DISPLAY = {"RHC": "RIHC"}
STRIP_REACHES = REACH_ORDER[:6]  # tributaries; mainstem reaches carry no capacity, so their rows are zero
REACH_GROUP_STARTS = (5,)  # first index of Peshastin
DIVERGING_CMAP = "RdBu"  # same as Figure 7: red = negative, blue = positive
LINTHRESH = 1e-3  # $/(cfs-week)^2
ZERO_TOL = 1e-9  # N*/(cfs-week)^2; weeks below this in every panel are collapsed


def downstream_reaches(basin, node):
    """Reaches that water left in stream at node flows through (same routing as J)."""
    reaches = set()
    while basin.G.out_degree(node):
        child = next(iter(basin.G.successors(node)))
        reach = basin.G[node][child].get("reach")
        if reach is not None:
            reaches.add(str(reach))
        node = child
    return reaches


def scenario_values(hydrograph, origin, wtp_label):
    """Week blocks (N*) and the diversion x reach matrix (N*) for one hydrograph."""
    basin, route = build_origin_route(hydrograph, origin, wtp_label)
    directions = build_directions(WEEKS, DEFAULT_ZONES)
    _, hessian = gradient_and_hessian(basin, route, directions)
    index = {z: [d.index for d in directions if d.zone == z] for z in DEFAULT_ZONES}
    blocks = {z: hessian[np.ix_(index[z], index[z])] for z in DEFAULT_ZONES}
    blocks["DI1xDP"] = hessian[np.ix_(index["DI1"], index["DP"])]  # rows DI weeks, columns DP weeks

    flows = {r: np.asarray(q, float) for r, q in route["reach_flow_path"].items()}
    d = season_abundance_derivatives(basin, flows)
    reaches, route_weeks = d["reaches"], [int(w) for w in route["weeks"]]
    H = d["hessian"].reshape(len(reaches), len(route_weeks), len(reaches), len(route_weeks))
    same_week = np.mean([H[:, route_weeks.index(w), :, route_weeks.index(w)] for w in WEEKS], axis=0)
    # Reaches with no modeled capacity (e.g. mainstem when its share is zero) have zero cross-partials.
    padded = np.zeros((len(REACH_ORDER), len(REACH_ORDER)))
    present = [k for k, r in enumerate(REACH_ORDER) if r in reaches]
    order = [reaches.index(REACH_ORDER[k]) for k in present]
    padded[np.ix_(present, present)] = same_week[np.ix_(order, order)]
    same_week = padded
    J = np.array([[1.0 if r in downstream_reaches(basin, z) else 0.0 for r in REACH_ORDER] for z in DEFAULT_ZONES])
    by_reach = (J @ same_week).T  # reach x diversion

    # The strip summed over DP's path must reproduce the mean same-week DI x DP value.
    check = sum(by_reach[k, 0] for k in range(len(REACH_ORDER)) if J[1, k])
    if not np.isclose(check, np.mean(np.diag(blocks["DI1xDP"])), rtol=1e-8, atol=1e-14):
        raise RuntimeError("Reach decomposition does not reproduce the DI x DP same-week cross-partial.")
    if np.any(by_reach[len(STRIP_REACHES) :]):
        raise RuntimeError("Mainstem reaches have nonzero cross-partials; restore their rows in the strip.")
    return blocks, by_reach


def week_groups(results):
    """Indices of WEEKS grouped so that runs of all-zero weeks form one bin."""
    active = np.zeros(len(WEEKS), bool)
    for blocks, _ in results.values():
        for name in WEEK_PANELS:
            nonzero = np.abs(blocks[name]) > ZERO_TOL
            active |= nonzero.any(axis=0) | nonzero.any(axis=1)
    groups, i = [], 0
    while i < len(WEEKS):
        j = i
        if not active[i]:
            while j + 1 < len(WEEKS) and not active[j + 1]:
                j += 1
        groups.append(list(range(i, j + 1)))
        i = j + 1
    return groups


def week_date(week):
    return BASE_DATE + pd.Timedelta(days=7 * (int(week) - 1))


def week_ticks(groups):
    """Semimonthly ticks plus one label per collapsed bin; lines bounding each bin."""
    ticks, breaks = [], []
    for k, group in enumerate(groups):
        if len(group) > 1:
            end = week_date(WEEKS[group[-1]]) + pd.Timedelta(days=6)
            start = week_date(WEEKS[group[0]])
            ticks.append((k, rf"$\leq${end:%m-%d}" if group[0] == 0 else f"{start:%m-%d}–{end:%m-%d}"))
            breaks += [k - 0.5, k + 0.5]
    dates = [pd.Timestamp(year=BASE_DATE.year, month=month, day=day) for month in range(5, 11) for day in (1, 15)]
    collapsed_bins = {k for k, group in enumerate(groups) if len(group) > 1}
    for k, group in enumerate(groups):
        if len(group) == 1 and k - 1 not in collapsed_bins and k + 1 not in collapsed_bins:
            start = week_date(WEEKS[group[0]])
            ticks.extend((k, f"{date:%m-%d}") for date in dates if start <= date < start + pd.Timedelta(days=7))
    ticks.sort()
    breaks = [b for b in breaks if -0.5 < b < len(groups) - 0.5]
    return [k for k, _ in ticks], [label for _, label in ticks], breaks


def collapse(block, groups):
    """Keep single weeks; collapsed bins are all zero by construction."""
    return np.array([[block[gi[0], gj[0]] if len(gi) == 1 and len(gj) == 1 else 0.0 for gj in groups] for gi in groups])


def plot(results, wtp, outpath):
    groups = week_groups(results)
    tick_pos, tick_labels, breaks = week_ticks(groups)
    week_values = [blocks[name] for blocks, _ in results.values() for name in WEEK_PANELS]
    reach_values = [by_reach for _, by_reach in results.values()]
    limit = max(LINTHRESH, wtp * max(np.max(np.abs(values)) for values in week_values + reach_values))
    norm = SymLogNorm(linthresh=LINTHRESH, linscale=0.7, vmin=-limit, vmax=limit, base=10, clip=False)
    minor_ticks = np.setdiff1d(np.arange(len(groups)), tick_pos)
    reach_labels = [REACH_DISPLAY.get(r, r) for r in STRIP_REACHES]

    fig, axes = plt.subplots(2, 4, figsize=FIGSIZE, gridspec_kw={"width_ratios": [1, 1, 1, 0.50]})
    for row, (hydrograph, label) in enumerate(HYDROGRAPHS):
        blocks, by_reach = results[hydrograph]
        for col, name in enumerate(WEEK_PANELS):
            ax = axes[row, col]
            image = ax.imshow(
                wtp * collapse(blocks[name], groups),
                cmap=DIVERGING_CMAP,
                norm=norm,
                interpolation="nearest",
                rasterized=True,
            )
            ax.set_xticks(
                tick_pos, tick_labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=FONT["tick_label"]
            )
            ax.set_yticks(tick_pos, tick_labels, fontsize=FONT["tick_label"])
            ax.set_xticks(minor_ticks, minor=True)
            ax.set_yticks(minor_ticks, minor=True)
            ax.tick_params(axis="x", labelbottom=row == 1, bottom=True)
            ax.tick_params(axis="y", labelleft=col == 0, left=True)
            ax.tick_params(which="major", length=3)
            ax.tick_params(which="minor", length=1.5)
            for b in breaks:
                ax.axhline(b, color="0.4", linewidth=0.8)
                ax.axvline(b, color="0.4", linewidth=0.8)
            if row == 0:
                ax.set_title(PANEL_TITLES[name], fontsize=FONT["panel_title"], pad=8)
            if row == 1:
                ax.set_xlabel("DP date (rows: DI date)" if name == "DI1xDP" else "Date", fontsize=FONT["axis_label"])
            if col == 0:
                ax.set_ylabel(f"{label}\nDate", fontsize=FONT["axis_label"])

        ax = axes[row, 3]
        ax.imshow(
            wtp * by_reach[: len(STRIP_REACHES)], cmap=DIVERGING_CMAP, norm=norm, interpolation="nearest", rasterized=True, aspect="auto"
        )
        for start in REACH_GROUP_STARTS:
            ax.axhline(start - 0.5, color="white", linewidth=1.0)
        ax.set_yticks(range(len(STRIP_REACHES)))
        ax.set_yticklabels(reach_labels, fontsize=FONT["tick_label"])
        ax.set_xticks(range(len(DEFAULT_ZONES)))
        ax.xaxis.tick_top()
        ax.set_xticklabels([diversion_label(z) for z in DEFAULT_ZONES], fontsize=FONT["tick_label"])
        ax.tick_params(length=2)

    fig.subplots_adjust(left=0.13, right=0.88, bottom=0.25, top=0.91, wspace=0.19, hspace=0.09)
    fig.canvas.draw()
    for row in range(2):
        ref, strip = axes[row, 2].get_position(), axes[row, 3].get_position()
        axes[row, 3].set_position([strip.x0 + 0.050, ref.y0, strip.width, ref.height])

    cax = fig.add_axes([0.24, 0.088, 0.52, 0.024])
    cbar = fig.colorbar(image, cax=cax, orientation="horizontal")
    decades = 10.0 ** np.arange(np.log10(LINTHRESH), np.floor(np.log10(limit)) + 1, 2)
    cbar.set_ticks(np.r_[-decades[::-1], 0.0, decades])
    cbar.ax.minorticks_off()
    cbar.ax.tick_params(labelsize=FONT["colorbar_tick"], length=3)
    cbar.set_label("Cross-partial", fontsize=FONT["colorbar_label"])
    add_per_af_colorbar_ticks(
        cax,
        norm,
        r"\$/AF$^2$",
        first_decade=-5,
        cfs_week_factor=AF_PER_CFS_WEEK**2,
        decade_step=2,
        fontsize=FONT["colorbar_tick"],
    )
    cax.text(1.015, -0.35, r"\$/(cfs-week)$^2$", transform=cax.transAxes, va="top", fontsize=FONT["tick_label"])
    for x, text, align in ((-0.02, "Diminishing returns\nor substitutes", "right"), (1.02, "Complements", "left")):
        cax.text(x, 0.5, text, transform=cax.transAxes, ha=align, va="center", fontsize=FONT["axis_label"])
    fig.savefig(outpath, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved figure to: {outpath}")
    print(f"Collapsed bins: {[len(g) for g in groups if len(g) > 1]} weeks; axis {len(groups)} of {len(WEEKS)}")


def main():
    parser = argparse.ArgumentParser(description="Plot analytical cross-partial heatmaps (Figure 5).")
    parser.add_argument(
        "--origin", choices=("wmax", "agmax"), default="wmax", help="Allocation at which the Hessian is evaluated."
    )
    parser.add_argument("--wtp-label", default=CENTRAL_WTP_LABEL, help="WTP case (sets the origin and $ scale).")
    parser.add_argument("--output-dir", default=str(FIGURES))
    parser.add_argument("--outfile", default="figure_5_cross_partials.pdf")
    args = parser.parse_args()

    wtp = float(WTP_CASES[args.wtp_label])
    results = {h: scenario_values(h, args.origin, args.wtp_label) for h, _ in HYDROGRAPHS}
    for hydrograph, (blocks, _) in results.items():
        X = wtp * blocks["DI1xDP"]
        print(
            f"{hydrograph}: DI x DP same-week sum {np.trace(X):,.2f}, cross-week sum {X.sum() - np.trace(X):,.2f}, "
            f"season {X.sum():,.2f} $/(cfs-week)^2"
        )
    os.makedirs(args.output_dir, exist_ok=True)
    plot(results, wtp, os.path.join(args.output_dir, args.outfile))


if __name__ == "__main__":
    main()
