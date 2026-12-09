"""Figure A2."""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter, NullLocator

from model.ag_opportunity_cost import NODE_CROP_SHARES
from model.settings import AF_PER_CFS_WEEK
from analysis.s4_2_marginal_values import SUPPLY_DATES
from figures.style import ORCHARD_CURTAILMENT_START
from figures.style import FONT, apply_font_style

apply_font_style()

# Load data
from paths import FIGURES, INPUTS  # noqa: E402

mc = pd.read_csv(INPUTS / "ac_lookup.csv")
irr = pd.read_csv(INPUTS / "irr_demand.csv")

# Parse dates like "1-May"
mc["date"] = pd.to_datetime(mc["DATE"], format="%d-%b", errors="coerce").map(
    lambda d: d.replace(year=2025) if pd.notna(d) else d
)
irr["date"] = pd.to_datetime(irr["DATE"], format="%d-%b", errors="coerce").map(
    lambda d: d.replace(year=2025) if pd.notna(d) else d
)

mc_cols = [c for c in mc.columns if c not in ["DATE", "date"]]
irr_cols = [c for c in irr.columns if c not in ["DATE", "date"]]

# Numeric columns
for c in mc_cols:
    mc[c] = pd.to_numeric(mc[c], errors="coerce")
for c in irr_cols:
    irr[c] = pd.to_numeric(irr[c], errors="coerce")

mc = mc.sort_values("date")
irr = irr.sort_values("date")

# Optional: mask sentinel MC values
for c in mc_cols:
    mc[c] = mc[c].mask(mc[c] > 64403)

# Crop colors (colorblind-safe)
MC_COLORS = {
    "APPLE": "#009E73",  # bluish green
    "PEAR": "#D08C00",  # dark amber
    "CHERRY": "#CC3311",  # red
    "ALF_GH": "#332288",  # indigo
}

ZONE_TO_IRR_COL = {"DI1": "Icicle", "DP": "Peshastin", "DH": "Highline"}



def build_crop_duty_df(irr_df):
    out = pd.DataFrame({"date": irr_df["date"].copy()})

    for crop in ["APPLE", "PEAR", "CHERRY", "ALFALFA"]:
        total = np.zeros(len(irr_df), dtype=float)
        for zone, shares in NODE_CROP_SHARES.items():
            irr_col = ZONE_TO_IRR_COL[zone]
            total += irr_df[irr_col].to_numpy(dtype=float) * float(shares.get(crop, 0.0))
        out[crop] = total

    return out


crop_duty = build_crop_duty_df(irr)

# Plot: two stacked panels sharing the date axis
#   top    - single-week cost of full curtailment
#   bottom - irrigation duty by crop (summed over diversions) and by diversion
from matplotlib.lines import Line2D


# District totals are gray so they are not read as crops.
DISTRICT_STYLES = {
    "Icicle": dict(color="0.25", linestyle="--"),
    "Peshastin": dict(color="0.45", linestyle=(0, (9, 2.5))),
    "Highline": dict(color="0.6", linestyle=(0, (6, 1.5, 1, 1.5, 1, 1.5))),
}
CROP_COLOR_KEYS = {"APPLE": "APPLE", "PEAR": "PEAR", "CHERRY": "CHERRY", "ALFALFA": "ALF_GH"}
# Linear y-axes; the top panel needs headroom so the stage labels clear the
# highest cost lines.
STAGE_LABEL_Y = 0.88  # axes fraction, top panel
CROP_LW = 1.5  # crop lines and their legend entries (as in Figures 3 and 8)

os.makedirs(FIGURES, exist_ok=True)
fig, (ax_cost, ax_duty) = plt.subplots(2, 1, figsize=(7.5, 3.6), sharex=True, gridspec_kw={"height_ratios": [1, 1]})

# Top: single-week cost of full curtailment
season_end = mc["date"].iloc[-1] + pd.Timedelta(days=7)
mc_plot = pd.concat([mc, mc.tail(1).assign(date=season_end)], ignore_index=True)
for c in mc_cols:
    ax_cost.plot(mc_plot["date"], mc_plot[c], color=MC_COLORS[c], linewidth=CROP_LW, alpha=0.95)


# Bottom: duty by crop (summed over diversions) and by diversion
for crop in ["APPLE", "PEAR", "CHERRY", "ALFALFA"]:
    ax_duty.plot(
        crop_duty["date"], crop_duty[crop], color=MC_COLORS[CROP_COLOR_KEYS[crop]], linewidth=CROP_LW, alpha=0.95
    )
for district, style in DISTRICT_STYLES.items():
    ax_duty.plot(irr["date"], irr[district], linewidth=1.3, **style)


def _decade_label(value, _pos=None):
    return "0" if value == 0 else rf"$10^{{{int(round(np.log10(value)))}}}$"


def _symlog_axis(ax, ymax, linthresh):
    """Symlog y-axis from 0 with ticks at 0 and each power of ten (as in the discharge figure)."""
    ax.set_yscale("symlog", linthresh=linthresh, linscale=1.0)
    ax.set_ylim(0, ymax)
    decades = [10.0**n for n in range(-3, 8) if linthresh <= 10.0**n <= ymax]
    ax.set_yticks([0.0, *decades])
    ax.yaxis.set_major_formatter(FuncFormatter(_decade_label))
    ax.yaxis.set_minor_locator(NullLocator())


def _af_axis(ax, ymax, linthresh, factor, af_label):
    """Symlog axis plus a right-hand AF axis. The twin's limits and linear range are the
    left ones times the unit factor, so its ticks sit at exactly the converted values."""
    _symlog_axis(ax, ymax, linthresh)
    twin = ax.twinx()
    _symlog_axis(twin, ymax * factor, linthresh * factor)
    twin.set_ylabel(af_label)
    twin.grid(False)


# Symlog: linear below the threshold, decades above; tops leave room for the stage labels.
_af_axis(ax_cost, 1e6, 100.0, 1.0 / AF_PER_CFS_WEEK, "($/AF)")
_af_axis(ax_duty, 400.0, 1.0, AF_PER_CFS_WEEK, "(AF)")
ax_cost.set_ylabel("Avg. cost\n($/cfs-week)")
ax_duty.set_ylabel("Duty\n(cfs-week)")

# Stage boundaries on both panels; labels on the top panel only
for ax in (ax_cost, ax_duty):
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.axvline(ORCHARD_CURTAILMENT_START, color="black", linestyle="--", linewidth=1)
label_box = dict(facecolor="white", edgecolor="none", pad=1)
label_transform = ax_cost.get_xaxis_transform()
for x, text, ha in (
    (ORCHARD_CURTAILMENT_START - pd.Timedelta(days=10), "I", "center"),
    (ORCHARD_CURTAILMENT_START + pd.Timedelta(days=10), "II", "center"),
):
    ax_cost.text(x, STAGE_LABEL_Y, text, ha=ha, va="center", transform=label_transform, bbox=label_box)

# X-axis formatting (shared)
ax_duty.set_xlabel("Date")
ax_duty.set_xticks(pd.to_datetime(SUPPLY_DATES[::2]))
ax_duty.set_xticks(pd.to_datetime(SUPPLY_DATES[1::2]), minor=True)
ax_duty.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
ax_duty.set_xlim(pd.Timestamp(SUPPLY_DATES[0]), pd.Timestamp(SUPPLY_DATES[-1]))
plt.setp(ax_duty.get_xticklabels(), rotation=45, ha="right")

# Legend: color = crop; line style = quantity
crop_handles = [
    Line2D([0], [0], color=MC_COLORS[col], linewidth=CROP_LW, label=label)
    for col, label in (("APPLE", "Apple"), ("PEAR", "Pear"), ("CHERRY", "Cherry"), ("ALF_GH", "Alfalfa/grass hay"))
]
district_handles = [
    Line2D([0], [0], linewidth=1.3, label=district, **DISTRICT_STYLES[district])
    for district in ("Icicle", "Peshastin", "Highline")  # upstream to downstream
]
legend_kw = dict(
    loc="lower center",
    frameon=False,
    handlelength=2.0,
    columnspacing=0.9,
    handletextpad=0.5,
    fontsize=FONT["legend_entry"],
    title_fontproperties={"size": FONT["legend_title"]},
)
fig.legend(handles=crop_handles, ncol=4, title="Crop (all panels)", bbox_to_anchor=(0.27, 0.025), **legend_kw)
fig.legend(
    handles=district_handles,
    ncol=3,
    title="Diversion total duty (bottom panel)",
    bbox_to_anchor=(0.77, 0.025),
    **legend_kw,
)

plt.tight_layout(rect=[0, 0.11, 1, 1])
fig.align_ylabels([ax_cost, ax_duty])
plt.savefig(FIGURES / "figure_a2_costs_duty.pdf", bbox_inches="tight")
plt.show()
plt.close()
