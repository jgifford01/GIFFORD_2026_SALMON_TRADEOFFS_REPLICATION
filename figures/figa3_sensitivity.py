"""Figure A3."""

from __future__ import annotations

import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import SymLogNorm
from matplotlib.patches import Rectangle

from analysis.s4_1_policies import DECISION_WEEKS
from analysis.a6_sensitivity import OUTPUT_DIR, OUTPUT_FILE
from figures.style import FONT, apply_font_style
from paths import FIGURES

apply_font_style()
DATA_PATH = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
PLOT_OUTPUT = os.path.join(str(FIGURES), "figure_a3_sensitivity.pdf")

FIG_WIDTH_IN = 7.5
FIG_HEIGHT_IN = 7.4
EMPTY_COLOR = "0.96"  # blank cells, as the zero bins in Figure 5
HATCH = "xxx"  # light cross-hatch on blank cells so they do not read as zero
HATCH_COLOR = "0.78"
HATCH_LINEWIDTH = 0.4
CMAP = "RdBu"  # as in Figures 5 and 7: red = negative, blue = positive
BASE_DATE = pd.Timestamp("2025-01-01")

HYDROGRAPHS = {"medoid": "Medoid ($y^*$)", "drought": r"Drought ($\underset{\_\_}{y}$)"}
# Rows: (elasticity column, weight column, y-axis label).
PANELS = [
    ("shadow_elasticity", "shadow_value", "Shadow value"),
    ("augmentation_elasticity", "augmentation", "Augmentation"),
]

# Streamflow, then biological parameters, then crop-cost parameters, separated by dividers.
# Full names belong in the caption.
PARAMETER_LABELS = {
    "streamflow": r"$q^E$",
    "marine_survival": r"$p_{\mathrm{marine}}$",
    "overwinter_survival": r"$p_{\mathrm{winter}}$",
    "rearing_survival": r"$p_{\mathrm{rear}}$",
    "rearing_density": r"$\delta_{\mathrm{rear}}$",
    "wua_p_rearing": r"$\rho_{\mathrm{rear}}$",
    "egg_to_fry_survival": r"$p_{\mathrm{egg}}$",
    "fecundity": r"$f$",
    "spawning_survival": r"$p_{\mathrm{spawn}}$",
    "spawning_density": r"$\delta_{\mathrm{spawn}}$",
    "wua_p_spawning": r"$\rho_{\mathrm{spawn}}$",
    "pear_ratio": r"$r$",
    "postharvest_share": r"$s_{\mathrm{post}}$",
    "fruit_price": r"$P_c$",
    "hay_coefficient": r"$\bar c_h$",
}
LINTHRESH = 1.0  # color scale is linear within +/- LINTHRESH and logarithmic beyond
COLORBAR_TICKS = (-5.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0)
DIVIDERS = (1, 11)  # below streamflow, and between biological and crop-cost parameters
ABUNDANCE_WIDTH = 0.12  # width of the season-level abundance column relative to a weekly panel
SHOW_PLOT = False


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    if missing := set(HYDROGRAPHS) - set(df["hydrograph"]):
        raise ValueError(f"No rows for {sorted(missing)} in {path}. Run analysis/a6_sensitivity.py first.")
    return df[df["parameter"].isin(PARAMETER_LABELS)]


def weekly_matrix(df: pd.DataFrame, value_col: str, weight_col: str, weeks) -> np.ndarray:
    """Parameter x week elasticities, weighted across diversions within each week."""
    d = df[np.isfinite(df[value_col]) & (df[weight_col] > 0.0)]
    d = d.assign(wv=d[value_col] * d[weight_col])
    g = d.groupby(["parameter", "week"])[["wv", weight_col]].sum()
    mean = (g["wv"] / g[weight_col]).unstack("week")
    return mean.reindex(index=list(PARAMETER_LABELS), columns=weeks).to_numpy(dtype=float)


def page_width_in(pdf_path: str) -> float:
    with open(pdf_path, "rb") as handle:
        match = re.search(rb"/MediaBox\s*\[\s*([\d.\-]+)\s+[\d.\-]+\s+([\d.\-]+)", handle.read())
    return (float(match.group(2)) - float(match.group(1))) / 72.0


def date_ticks(weeks):
    """Semimonthly ticks (as in Figure 5) at the week containing each date."""
    dates = [pd.Timestamp(year=BASE_DATE.year, month=m, day=d) for m in range(5, 11) for d in (1, 15)]
    ticks = []
    for k, week in enumerate(weeks):
        start = BASE_DATE + pd.Timedelta(days=7 * (week - 1))
        ticks.extend((k, f"{date:%m-%d}") for date in dates if start <= date < start + pd.Timedelta(days=7))
    return [k for k, _ in ticks], [label for _, label in ticks]


def hatch_background(ax):
    """Fill the axes with the blank-cell color and a light cross-hatch, beneath the heatmap."""
    ax.add_patch(
        Rectangle(
            (0, 0), 1, 1, transform=ax.transAxes, facecolor=EMPTY_COLOR, edgecolor=HATCH_COLOR,
            hatch=HATCH, linewidth=0, zorder=0,
        )
    )


def plot_heatmaps(df: pd.DataFrame, outfile: str = PLOT_OUTPUT) -> None:
    weights = df[df["shadow_value"] > 0].drop_duplicates(["hydrograph", "zone", "week"])
    by_week = weights.groupby(["hydrograph", "week"])["shadow_value"].sum()
    first, last = by_week.index.get_level_values("week").min(), by_week.index.get_level_values("week").max()
    weeks = [w for w in DECISION_WEEKS if first <= w <= last]
    tick_pos, tick_labels = date_ticks(weeks)
    abundance = {
        hydrograph: df[df["hydrograph"] == hydrograph]
        .groupby("parameter")["abundance_elasticity"]
        .first()
        .reindex(list(PARAMETER_LABELS))
        .to_numpy(dtype=float)[:, None]
        for hydrograph in HYDROGRAPHS
    }
    matrices = {
        (hydrograph, value_col): weekly_matrix(df[df["hydrograph"] == hydrograph], value_col, weight_col, weeks)
        for hydrograph in HYDROGRAPHS
        for value_col, weight_col, _ in PANELS
    }
    limit = max(np.nanmax(np.abs(Z)) for Z in (*matrices.values(), *abundance.values()))  # full range
    norm = SymLogNorm(linthresh=LINTHRESH, linscale=1.0, vmin=-limit, vmax=limit, base=10)
    cmap = plt.get_cmap(CMAP).copy()
    cmap.set_bad(alpha=0.0)  # blank cells show the hatched background
    plt.rcParams["hatch.linewidth"] = HATCH_LINEWIDTH

    fig, axes = plt.subplots(
        len(HYDROGRAPHS),
        len(PANELS) + 1,
        figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN),
        squeeze=False,
        gridspec_kw={"width_ratios": [1.0] * len(PANELS) + [ABUNDANCE_WIDTH]},
    )
    for row, (hydrograph, label) in enumerate(HYDROGRAPHS.items()):
        for col, (value_col, weight_col, title) in enumerate(PANELS):
            ax = axes[row, col]
            Z = matrices[(hydrograph, value_col)]
            hatch_background(ax)
            image = ax.imshow(
                np.ma.masked_invalid(Z), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest", rasterized=True
            )
            [ax.axhline(k - 0.5, color="0.4", linewidth=0.8) for k in DIVIDERS]
            ax.set_xticks(
                tick_pos, tick_labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=FONT["tick_label"]
            )
            ax.set_xticks(np.setdiff1d(np.arange(len(weeks)), tick_pos), minor=True)
            ax.set_yticks(range(len(PARAMETER_LABELS)), list(PARAMETER_LABELS.values()), fontsize=FONT["tick_label"])
            ax.tick_params(axis="x", labelbottom=row == len(HYDROGRAPHS) - 1)
            ax.tick_params(axis="y", labelleft=col == 0)
            ax.tick_params(which="major", length=3)
            ax.tick_params(which="minor", length=1.5)
            if row == 0:
                ax.set_title(title, fontsize=FONT["panel_title"], pad=8)
            if row == len(HYDROGRAPHS) - 1:
                ax.set_xlabel("Date", fontsize=FONT["axis_label"])
            if col == 0:
                ax.set_ylabel(f"{label}\nParameter", fontsize=FONT["axis_label"])

        ax = axes[row, -1]
        hatch_background(ax)
        ax.imshow(
            np.ma.masked_invalid(abundance[hydrograph]),
            cmap=cmap,
            norm=norm,
            aspect="auto",
            interpolation="nearest",
            rasterized=True,
        )
        [ax.axhline(k - 0.5, color="0.4", linewidth=0.8) for k in DIVIDERS]
        ax.set_xticks([])
        ax.set_yticks(range(len(PARAMETER_LABELS)))
        ax.tick_params(axis="y", labelleft=False, length=3)
        if row == 0:
            ax.set_title("Abundance", fontsize=FONT["panel_title"], pad=8)
        if row == len(HYDROGRAPHS) - 1:
            ax.set_xlabel("Season", fontsize=FONT["axis_label"])

    fig.subplots_adjust(left=0.13, right=0.94, bottom=0.19, top=0.95, wspace=0.08, hspace=0.08)
    cax = fig.add_axes([0.30, 0.055, 0.42, 0.02])
    cbar = fig.colorbar(image, cax=cax, orientation="horizontal")
    cbar.set_ticks([t for t in COLORBAR_TICKS if abs(t) <= limit])
    cbar.set_ticklabels([f"{t:g}" for t in COLORBAR_TICKS if abs(t) <= limit])
    cbar.ax.minorticks_off()
    cbar.ax.tick_params(labelsize=FONT["colorbar_tick"], length=3)
    cbar.set_label("Elasticity", fontsize=FONT["colorbar_label"])

    os.makedirs(os.path.dirname(outfile) or ".", exist_ok=True)
    fig.savefig(outfile, dpi=300)
    print(f"Saved {outfile} ({FIG_WIDTH_IN:.2f} in wide)")
    if outfile.lower().endswith(".pdf"):
        width = page_width_in(outfile)
        if not np.isclose(width, FIG_WIDTH_IN, atol=0.01):
            raise RuntimeError(f"{outfile} is {width:.3f} in wide, not {FIG_WIDTH_IN} in")
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    plot_heatmaps(load_data())
