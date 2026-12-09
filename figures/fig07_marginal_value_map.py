"""Figure 7."""

from __future__ import annotations

import argparse
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import networkx as nx
import numpy as np
from matplotlib.colors import SymLogNorm

from analysis.s4_1_policies import CENTRAL_WTP_LABEL, DECISION_WEEKS, WTP_CASES
from analysis.s4_3_substitution import build_origin_route
from model.derivatives import DEFAULT_ZONES, season_abundance_derivatives
from paths import FIGURES
from figures.style import AF_PER_CFS_WEEK, NODE_LONLAT
from figures.style import FONT, add_per_af_colorbar_ticks, apply_font_style

apply_font_style()

HYDROGRAPHS = ("medoid", "drought")
HYDROGRAPH_DISPLAY_LABELS = {"medoid": r"Medoid ($y^*$)", "drought": r"Drought ($\underset{\_\_}{y}$)"}
DIVERSION_NODES = ["DI1", "DP", "DH"]
DISPLAY_LABELS = {"DI1": "DI", "DP": "DP", "DH": "DH", "DI2": "", "JS": "", "HI": "", "S2": "", "RH": ""}
INFLOW_SOURCES = {"XI", "XW", "XC", "XP", "XM", "XS"}
INFLOW_REACHES = {"Icicle_In", "Chumstick_In", "Peshastin_In", "Mission_In", "Snow_In"}

_lons = np.array([lon for lon, _ in NODE_LONLAT.values()])
_lats = np.array([lat for _, lat in NODE_LONLAT.values()])
MAP_POS = {
    node: ((lon - _lons.min()) / (_lons.max() - _lons.min()), (lat - _lats.min()) / (_lats.max() - _lats.min()))
    for node, (lon, lat) in NODE_LONLAT.items()
}
FIGSIZE = (7.5, 3.7)
REACH_LW = 4.8  # uniform reach width (pt); color carries the information
CASING = "0.55"
CMAP = "viridis"
LINTHRESH = 1e-2  # $/cfs-week; linear from 0 to here, decades beyond
HIDDEN_NODES = {"DC", "DM", "DI2", "JS", "HI", "S2", "RH"}
INFLOW_CONNECTIONS = [("XI", "DI1"), ("XS", "JS"), ("XW", "JW1"), ("XC", "JW2-2"), ("XP", "DP"), ("XM", "JW3-2")]
LABEL_FONT = FONT["map_label"]
# Node ID placement (dx, dy, ha, va) in map units.
LABEL_OFFSETS = {
    "XC": (0.03, 0, "left", "center"),
    "XW": (-0.03, 0, "right", "center"),
    "JW1": (-0.035, 0, "right", "center"),
    "JW2-1": (0, 0.045, "center", "bottom"),
    "JW2-2": (0.03, 0.02, "left", "bottom"),
    "JW3-1": (0.035, 0, "left", "center"),
    "DP": (0, 0.045, "center", "bottom"),
    "XP": (-0.03, 0, "right", "center"),
    "DH": (0.035, 0.02, "left", "bottom"),
    "XM": (-0.03, 0, "right", "center"),
    "JW3-2": (0.035, 0, "left", "center"),
    "OUT": (0.035, 0, "left", "center"),
    "XI": (-0.03, 0, "right", "center"),
    "DI1": (-0.04, 0, "right", "center"),
    "XS": (0.03, 0, "left", "center"),
}

# Schematic placement shared with Figure 2: Chumstick Creek sits just above its junction.
POS = dict(MAP_POS)
POS["XC"] = (POS["XC"][0], POS["JW2-2"][1] + 0.14)


def is_inflow_edge(u, v, reach):
    """True for edges that only bring exterior inflow into the network."""
    if u in INFLOW_SOURCES:
        return True
    if isinstance(reach, str) and (reach in INFLOW_REACHES or reach.endswith("_In")):
        return True
    return False


def downstream_reaches(G, node):
    """Reaches that water at node flows through, in order."""
    reaches = []
    while G.out_degree(node):
        child = next(iter(G.successors(node)))
        reach = G[node][child].get("reach")
        if reach is not None:
            reaches.append(str(reach))
        node = child
    return reaches


def total_marginal_values(hydrograph, wtp_label):
    """Total derivative ($/cfs-week) for flow entering each reach, and at each diversion."""
    basin, route = build_origin_route(hydrograph, "wmax", wtp_label)
    flows = {r: np.asarray(q, float) for r, q in route["reach_flow_path"].items()}
    d = season_abundance_derivatives(basin, flows, include_hessian=False)
    route_weeks = [int(w) for w in route["weeks"]]
    rows = [route_weeks.index(int(w)) for w in DECISION_WEEKS]
    gradient = d["gradient"].reshape(len(d["reaches"]), len(route_weeks))[:, rows]
    wtp = float(WTP_CASES[wtp_label])
    partial = {r: wtp * gradient[k].mean() for k, r in enumerate(d["reaches"])}  # $/cfs-week

    G = basin.G
    # Keyed by edge: an in-channel link without a reach (e.g. DI2 -> HI) carries the
    # value of water at its downstream node.
    total = {}
    for u, v, data in G.edges(data=True):
        reach = data.get("reach")
        own = partial.get(str(reach), 0.0) if reach is not None else 0.0
        total[(u, v)] = own + sum(partial.get(r, 0.0) for r in downstream_reaches(G, v))
    diversion = {z: sum(partial.get(r, 0.0) for r in downstream_reaches(G, z)) for z in DEFAULT_ZONES}
    return G, total, diversion


def draw_map(ax, G, total, norm, cmap):
    channel = [
        (u, v)
        for u, v, data in G.edges(data=True)
        if not is_inflow_edge(u, v, data.get("reach")) and not {u, v} & {"DC", "DM"}
    ]
    nx.draw_networkx_edges(
        G,
        POS,
        edgelist=INFLOW_CONNECTIONS,
        width=1.0,
        style="dashed",
        edge_color="gray",
        alpha=0.6,
        arrows=False,
        ax=ax,
    )
    # All casings first, then all colors, so segment joints show no pale ticks.
    nx.draw_networkx_edges(G, POS, edgelist=channel, width=REACH_LW + 1.2, edge_color=CASING, arrows=False, ax=ax)
    nx.draw_networkx_edges(
        G,
        POS,
        edgelist=channel,
        width=REACH_LW,
        edge_color=[cmap(norm(total[e])) for e in channel],
        arrows=False,
        ax=ax,
    )

    visible = [n for n in G.nodes() if n not in HIDDEN_NODES and n in POS]
    for n in visible:
        marker = "s" if n.startswith("X") else ("D" if n in DIVERSION_NODES else "o")
        size = {"s": 34, "D": 46, "o": 40}[marker]
        ax.scatter(
            *POS[n],
            s=size,
            marker=marker,
            facecolor="white",
            edgecolor="black",
            linewidth=1.1 if marker == "D" else 0.8,
            zorder=8,
        )
        dx, dy, ha, va = LABEL_OFFSETS.get(n, (0.03, 0, "left", "center"))
        ax.text(POS[n][0] + dx, POS[n][1] + dy, DISPLAY_LABELS.get(n, n), fontsize=LABEL_FONT, ha=ha, va=va, zorder=9)

    xs = np.array([POS[n][0] for n in G.nodes() if n in POS])
    ys = np.array([POS[n][1] for n in G.nodes() if n in POS])
    ax.set_xlim(xs.min() - 0.03, xs.max() + 0.03)
    ax.set_ylim(ys.min() - 0.03, ys.max() + 0.03)
    ax.set_aspect("auto")
    ax.margins(0)
    ax.set_axis_off()


def decade_label(x, _pos=None):
    return "0" if x == 0 else rf"$10^{{{int(round(np.log10(x)))}}}$"


def main():
    parser = argparse.ArgumentParser(description="Map of the total marginal value of flow at W-max.")
    parser.add_argument("--wtp-label", default=CENTRAL_WTP_LABEL)
    parser.add_argument("--output-dir", default=str(FIGURES))
    parser.add_argument("--outfile", default="figure_7_marginal_value_map.pdf")
    args = parser.parse_args()

    results = {h: total_marginal_values(h, args.wtp_label) for h in HYDROGRAPHS}
    vmax = 10 ** np.ceil(np.log10(max(max(t.values()) for _, t, _ in results.values())))
    norm = SymLogNorm(linthresh=LINTHRESH, linscale=1.0, vmin=0.0, vmax=vmax, base=10)
    cmap = plt.get_cmap(CMAP)

    fig, axes = plt.subplots(1, len(HYDROGRAPHS), figsize=FIGSIZE)
    for ax, hydrograph in zip(axes, HYDROGRAPHS):
        G, total, diversion = results[hydrograph]
        # Flow entering the top of DI's and DP's first reach must equal their shadow values.
        for zone in ("DI1", "DP"):
            first = (zone, next(iter(G.successors(zone))))
            if not np.isclose(total[first], diversion[zone], rtol=1e-10, atol=1e-12):
                raise RuntimeError(f"Total derivative on {first} does not match {zone}'s shadow value.")
        print(
            f"{hydrograph}: shadow value "
            + ", ".join(
                f"{DISPLAY_LABELS.get(z, z)} {v:,.2f} $/cfs-week ({v / AF_PER_CFS_WEEK:,.2f} $/AF)"
                for z, v in diversion.items()
            )
        )
        draw_map(ax, G, total, norm, cmap)
        ax.text(
            0.5,
            1.03,
            HYDROGRAPH_DISPLAY_LABELS[hydrograph],
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10,
        )
    fig.subplots_adjust(left=0.03, right=0.97, top=0.905, bottom=0.30, wspace=0.02)

    # Colorbar styled as in Figure 4: decade ticks, $/AF on top, units at the right end.
    cax = fig.add_axes([0.27, 0.12, 0.48, 0.03])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks([t for t in (0, 1e-2, 1e-1, 1, 10, 100, 1000) if t <= vmax])
    cbar.ax.xaxis.set_major_formatter(mticker.FuncFormatter(decade_label))
    cbar.ax.minorticks_off()
    cbar.ax.tick_params(axis="x", bottom=True, direction="out", labelsize=FONT["colorbar_tick"], length=3.5, width=0.8)
    add_per_af_colorbar_ticks(cax, norm, "$/AF", first_decade=-3, tick_height=0.33)
    cax.texts[-1].set_x(1.045)
    cax.text(1.045, -0.35, "$/cfs-week", transform=cax.transAxes, va="top", fontsize=FONT["colorbar_tick"])

    os.makedirs(args.output_dir, exist_ok=True)
    outpath = os.path.join(args.output_dir, args.outfile)
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outpath}")


if __name__ == "__main__":
    main()
