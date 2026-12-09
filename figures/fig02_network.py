"""Figure 2."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from model.network import RiverNetwork
from paths import FIGURES
from figures.style import NODE_LONLAT

OUTPUT_PATH = FIGURES / "figure_2_network.pdf"
FIG_WIDTH_IN, FIG_HEIGHT_IN = 7.5, 4.6
NODE_SIZE = 250  # scatter marker area (pt^2)
# Map text is 8 pt so labels fit beside nodes and reaches. Node IDs are 6.5 pt to fit inside their
# markers, except the curtailable diversions (DI, DP, DH), which are 8 pt semibold. The legend is
# 10 pt, as in the other figures.
FONT = {"legend": 10.0, "name": 8.0, "reach": 8.0, "node": 6.5, "diversion": 8.0}
HABITAT_COLOR = "black"
HABITAT_LW = 2.4
ROUTING_COLOR = "black"
RETURN_COLOR = "black"
NODE_EDGE_LW = 1.2
SOURCE_COLOR = "black"  # WUA-source line of the reach labels
# Fills by node type; diversions use their irrigation district's Figure 1 color.
TYPE_FILL = {"inflow": "white", "diversion": "white", "fixed": "white", "return": "white", "junction": "white"}
DISTRICT_FILL: dict[str, str] = {}  # e.g. {"DI1": "#D9B476", "DP": "#92BC8A", "DH": "#A69AC7"} (Figure 1 IID, PID, WRD)
NODE_MARKERS = {"inflow": "s", "diversion": "D", "fixed": "^", "return": "v", "junction": "o"}
NODE_SCALE = {"inflow": 0.85, "diversion": 0.95, "fixed": 1.5, "return": 1.5, "junction": 2.4}
LONG_LABEL_SCALE = 1.8  # enlarges non-circle markers with 4+ character IDs; circles share one size
LABEL_DY = {"fixed": -0.03, "return": 0.03}  # text at the triangle centroid (in)
NODE_TYPE_LABELS = {
    "inflow": "Basin inflow",
    "diversion": "Curtailable diversion",
    "fixed": "Fixed withdrawal",
    "return": "Hatchery return",
    "junction": "Junction or outlet",
}

# Layout: Figure 7's node coordinates (figures/style.py NODE_LONLAT, scaled to the map area in
# inches). Figure 7 hides the closely spaced Icicle interior nodes; here they are spaced evenly
# along Figure 7's Icicle line from XI to JW1, and Snow Creek keeps its direction from JS.
MAP_W_IN, MAP_H_IN = 6.0, 4.4
ICICLE_INTERIOR = ("DI1", "JS", "DI2", "S2", "RH")  # upstream to downstream
ICICLE_STRETCH = 2.1  # Icicle drawn this many times Figure 7's XI-JW1 length, same direction
SNOW_CREEK_LENGTH_IN = 0.85


def _layout() -> dict[str, tuple[float, float]]:
    lons = [lon for lon, _ in NODE_LONLAT.values()]
    lats = [lat for _, lat in NODE_LONLAT.values()]
    scale = lambda lon, lat: (
        (lon - min(lons)) / (max(lons) - min(lons)) * MAP_W_IN,
        (lat - min(lats)) / (max(lats) - min(lats)) * MAP_H_IN,
    )
    pos = {node: scale(*lonlat) for node, lonlat in NODE_LONLAT.items()}
    x1, y1 = pos["JW1"]
    x0 = x1 + (pos["XI"][0] - x1) * ICICLE_STRETCH
    y0 = y1 + (pos["XI"][1] - y1) * ICICLE_STRETCH
    pos["XI"] = (x0, y0)
    for k, node in enumerate(ICICLE_INTERIOR, start=1):
        f = k / (len(ICICLE_INTERIOR) + 1)
        pos[node] = (x0 + f * (x1 - x0), y0 + f * (y1 - y0))
    pos["HI"] = pos["DI2"]
    pos["XP"] = (pos["XP"][0] - 0.25, pos["XP"][1])  # clear of the DP label
    # Chumstick Creek level with its junction, to the right, so it adds no height.
    pos["XC"] = (pos["JW2-2"][0] + 0.85, pos["JW2-2"][1])
    jx, jy = scale(*NODE_LONLAT["JS"])
    sx, sy = scale(*NODE_LONLAT["XS"])
    norm = ((sx - jx) ** 2 + (sy - jy) ** 2) ** 0.5
    pos["XS"] = (
        pos["JS"][0] + (sx - jx) / norm * SNOW_CREEK_LENGTH_IN,
        pos["JS"][1] + (sy - jy) / norm * SNOW_CREEK_LENGTH_IN,
    )
    return pos


POS = _layout()
HIDDEN = {"DC", "DM"}  # zero-withdrawal routing nodes
# Nodes drawn as one: the model keeps COIC (DI2, senior) and the hatchery (HI, junior)
# as two nodes at the same shared intake only to apply their withdrawals in priority order.
MERGED = {"HI": "DI2"}
DISPLAY = {"DI1": "DI", "RHC": "RIHC"}  # paper names for model node and reach ids
NODE_TYPE = {"DI1": "diversion", "DP": "diversion", "DH": "diversion", "DI2": "fixed", "HI": "fixed", "RH": "return"}
NOTES = {  # node -> (text, (dx, dy) in inches, ha)
    "XW": ("Wenatchee R.\n(USGS Plain)", (-0.2, 0.0), "right"),
    "XI": ("Icicle Creek\n(USGS, above Snow Cr.)", (-0.02, -0.33), "left"),
    "XS": ("Snow Creek\n(USFWS gauge)", (0.22, 0.0), "left"),
    "XC": ("Chumstick Creek", (0.17, 0.0), "left"),
    "XP": ("Peshastin Creek\n(gauge + PID add-back)", (0.05, -0.38), "center"),
    "XM": ("Mission Creek", (-0.17, -0.05), "right"),
    "DI1": ("IPID, Icicle Canal (RM 5.7)", (0.54, 0.16), "left"),
    "DI2": ("Shared intake (RM 4.5):\nCOIC and\nLeavenworth NFH", (0.38, -0.12), "left"),
    "S2": ("Structure 2 (RM 3.8)", (0.6, -0.04), "left"),
    "RH": ("Hatchery outfall (RM 2.8)", (0.2, -0.06), "left"),
    "DP": ("PID, Peshastin Ditch", (0.08, -0.26), "center"),
    "DH": ("Highline Canal", (0.2, 0.08), "left"),
    "OUT": ("Columbia R.", (0.22, -0.32), "right"),
}
CURVE_NAMES = {
    "RI": "EES 2005",
    "RIHC": "USFWS 2013",
    "RP": "EES 2005",
    "RW1": "EES 2005",
    "RW2": "EES 2005",
    "RW3": "EES 2005",
}
# Habitat reach labels sit beside the reach midpoint: +1 = left of the flow direction, -1 = right.
REACH_SIDE = {
    "RI1-1": 1,
    "RI1-2": 1,
    "RI1-3": 1,
    "RHC": 1,
    "RI1-4": 1,
    "RP": 1,
    "RW1": 1,
    "RW2-1": 1,
    "RW2-2": -1,
    "RW3-1": 1,
    "RW3-2": -1,
    "RW3-3": -1,
}
REACH_OFFSET_IN = 0.17
REACH_POSITION = {"RW3-2": 0.33, "RI1-4": 0.3, "RW2-1": 0.3}  # label position along the reach (default midpoint)


def marker_size(node: str) -> float:
    label = DISPLAY.get(node, node)
    kind = node_type(node)
    grow = LONG_LABEL_SCALE if len(label) > 3 and kind != "junction" else 1.0
    return NODE_SIZE * NODE_SCALE[kind] * grow


def shrink(node: str) -> float:
    """Arrow clearance (pt) so heads stop at the marker edge."""
    return 0.5 * marker_size(MERGED.get(node, node)) ** 0.5 + 1.5


def node_fill(node: str) -> str:
    return DISTRICT_FILL.get(node) or TYPE_FILL[node_type(node)]


def node_type(node: str) -> str:
    if node.startswith("X"):
        return "inflow"
    return NODE_TYPE.get(node, "junction")


def contracted_edges(basin) -> dict[tuple[str, str], str | None]:
    """Model edges, with hidden routing nodes contracted and merged nodes combined,
    mapped to their reach name."""
    edges = {}
    for u, v, data in basin.G.edges(data=True):
        if u in HIDDEN:
            continue
        reach = data.get("reach")
        if v in HIDDEN:
            (v,) = basin.G.successors(v)
            reach = None
        u, v = MERGED.get(u, u), MERGED.get(v, v)
        if u == v:
            continue
        edges[(u, v)] = reach
    return edges


def draw(basin):
    vm = basin.valuation_model
    habitat = {r for r in basin.reach_lengths if r in vm.wua_files}
    edges = contracted_edges(basin)

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN))
    for (u, v), reach in edges.items():
        is_habitat = reach in habitat
        ax.add_patch(
            FancyArrowPatch(
                POS[u],
                POS[v],
                arrowstyle="-|>",
                mutation_scale=9,
                lw=HABITAT_LW if is_habitat else 1.0,
                color=HABITAT_COLOR if is_habitat else ROUTING_COLOR,
                ls="-" if is_habitat else "--",
                shrinkA=shrink(u),
                shrinkB=shrink(v),
                zorder=2,
            )
        )
        if is_habitat:
            (ux, uy), (vx, vy) = POS[u], POS[v]
            length = ((vx - ux) ** 2 + (vy - uy) ** 2) ** 0.5
            side = REACH_SIDE.get(reach, 1)
            nx, ny = -(vy - uy) / length * side, (vx - ux) / length * side
            name = f"{DISPLAY.get(reach, reach)} {basin.reach_lengths[reach]:.1f} kft"
            source = CURVE_NAMES[vm.wua_parameter_locations[reach]]
            t = REACH_POSITION.get(reach, 0.5)
            # Two-tone label: each line drawn in its own two-line block (the other line blank)
            # so both blocks share one anchor and alignment.
            for text, color, weight in ((f"{name}\n ", "black", "normal"), (f" \n{source}", SOURCE_COLOR, "normal")):
                ax.text(
                    ux + t * (vx - ux) + nx * REACH_OFFSET_IN,
                    uy + t * (vy - uy) + ny * REACH_OFFSET_IN,
                    text,
                    fontsize=FONT["reach"],
                    color=color,
                    fontweight=weight,
                    linespacing=1.0,
                    ha="left" if nx > 0.35 else "right" if nx < -0.35 else "center",
                    va="bottom" if ny > 0.35 else "top" if ny < -0.35 else "center",
                )

    # Hatchery: non-consumptive withdrawal at HI, returned at RH.
    ax.add_patch(
        FancyArrowPatch(
            POS["DI2"],
            POS["RH"],
            arrowstyle="-|>",
            mutation_scale=9,
            lw=1.1,
            ls=":",
            color=RETURN_COLOR,
            connectionstyle="arc3,rad=0.55",
            shrinkA=shrink("DI2"),
            shrinkB=shrink("RH"),
            zorder=2,
        )
    )

    for node, (x, y) in POS.items():
        if node in HIDDEN or node in MERGED:
            continue
        kind = node_type(node)
        label = DISPLAY.get(node, node)
        size = marker_size(node)
        ax.scatter(
            x,
            y,
            s=size,
            marker=NODE_MARKERS[kind],
            facecolor=node_fill(node),
            edgecolor="black",
            lw=NODE_EDGE_LW,
            zorder=4,
        )
        label = DISPLAY.get(node, node)
        ax.text(
            x,
            y + LABEL_DY.get(kind, 0.0),
            label,
            fontsize=FONT["diversion"] if kind == "diversion" else FONT["node"],
            ha="center",
            va="center",
            color="black",
            fontweight="semibold" if kind == "diversion" else "normal",
            zorder=5,
        )
        if node in NOTES:
            text, (dx, dy), ha = NOTES[node]
            ax.text(x + dx, y + dy, text, fontsize=FONT["name"], ha=ha, va="center")

    def marker(kind, fill, size=7):
        return Line2D(
            [],
            [],
            marker=NODE_MARKERS[kind],
            ls="",
            markersize=size,
            markerfacecolor=fill,
            markeredgecolor="black",
            markeredgewidth=NODE_EDGE_LW,
        )

    handles, labels = [], []
    for kind in NODE_MARKERS:
        if kind == "diversion" and DISTRICT_FILL:  # one diamond per district color
            handles.append(tuple(marker(kind, fill, size=5.5) for fill in DISTRICT_FILL.values()))
        else:
            handles.append(marker(kind, TYPE_FILL[kind]))
        labels.append(NODE_TYPE_LABELS[kind])
    lines = [
        Line2D([], [], color=HABITAT_COLOR, lw=1.5, label="Habitat reach"),  # thin, as in the other legends
        Line2D([], [], color=ROUTING_COLOR, lw=1.0, ls="--", label="Routing only"),
        Line2D([], [], color=RETURN_COLOR, lw=1.1, ls=":", label="Hatchery bypass"),
    ]
    handles += lines
    labels += [line.get_label() for line in lines]
    # Legend in the empty lower-right corner of the map.
    ax.legend(
        handles=handles,
        labels=labels,
        loc="lower left",
        bbox_to_anchor=(1.05, -1.0),
        bbox_transform=ax.transData,
        borderaxespad=0.0,
        fontsize=FONT["legend"],
        frameon=False,
        ncol=2,
        handlelength=2.0,
        columnspacing=0.8,
        handletextpad=0.5,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
    )

    ax.set_xlim(-1.8, MAP_W_IN + 0.3)
    ax.set_ylim(-1.0, max(y for node, (_, y) in POS.items() if node not in HIDDEN) + 0.3)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    return fig, set(edges)


def main() -> None:
    basin = RiverNetwork(hydrograph="medoid")
    fig, drawn = draw(basin)
    expected = set(contracted_edges(basin))
    if drawn != expected:
        raise RuntimeError(f"Edges missing from the figure: {sorted(expected - drawn)}")
    unplaced = set(basin.G.nodes) - set(POS)
    if unplaced:
        raise RuntimeError(f"Nodes without a position: {sorted(unplaced)}")
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(OUTPUT_PATH)
    plt.close(fig)
    print(f"Saved {OUTPUT_PATH} ({FIG_WIDTH_IN:.2f} x {FIG_HEIGHT_IN:.2f} in)")


if __name__ == "__main__":
    main()
