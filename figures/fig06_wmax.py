"""Figure 6."""

import glob
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

import figures.curtailment_panels as aug
from analysis.s4_1_policies import WTP_DISPLAY_LABELS, WTP_ORDER
from model.settings import AF_PER_CFS_WEEK, DECISION_WEEKS
from paths import SHADOW_DIR
from figures.style import FONT, add_group_bracket, apply_font_style, diversion_label

apply_font_style()

ZONES = ["DI1", "DP", "DH"]
HYDROGRAPHS = ["medoid", "drought"]
STYLES = {"medoid": "-", "drought": "--"}
HYDROGRAPH_LABELS = {"medoid": r"Medoid ($y^*$)", "drought": r"Drought ($\underset{\_\_}{y}$)"}
AUG_LINTHRESH = aug.SYMLOG_LINTHRESH_CFS_WEEK


DATA_PATH = str(SHADOW_DIR)

WTP_LABELS = list(WTP_ORDER)
LABEL_TO_SUFFIX = {label: label for label in WTP_LABELS}
PLOT_WEEKS = list(DECISION_WEEKS)

BASE_DATE = pd.Timestamp("2025-01-01")
SYMLOG_LINTHRESH = 10.0  # $/cfs-week; linear region of the symlog axis


def week_to_date(week_series):
    return BASE_DATE + pd.to_timedelta((week_series - 1) * 7, unit="D")


def dollars_per_cfs_week_to_dollars_per_af(x):
    return x / AF_PER_CFS_WEEK


def dollars_per_af_to_dollars_per_cfs_week(x):
    return x * AF_PER_CFS_WEEK


# File loader


def load_shadow_dataset(hydrograph, label):
    """
    Expected filename pattern:
    shadow_values_{suffix}_{hydrograph}_singleton_irrigation_weeks_wmax_*.csv
    """
    suffix = LABEL_TO_SUFFIX[label]
    pattern = os.path.join(DATA_PATH, f"shadow_values_{suffix}_{hydrograph}_singleton_irrigation_weeks_wmax_*.csv")
    matches = glob.glob(pattern)

    if not matches:
        print(f"Warning: missing file for hydrograph={hydrograph}, label={label}")
        return None

    # If multiple files match, use the newest one
    path = max(matches, key=os.path.getmtime)
    df = pd.read_csv(path)

    # Keep only successful solves if available
    if "success" in df.columns:
        df = df[df["success"] == True].copy()

    required = {"start_week", "zone", "directional_derivative"}
    if not required.issubset(df.columns):
        print(f"Warning: required columns missing in {path}")
        return None
    if "node" not in df or not df["node"].eq(df["zone"]).all():
        raise ValueError(f"{path} does not contain diversion-node shadow values. Run analysis/s4_4_shadow_values.py.")

    df = df[df["n_weeks_in_direction"] == 1].copy()
    df["zone"] = df["zone"].replace({"DI": "DI1"})
    df["week"] = pd.to_numeric(df["start_week"], errors="coerce").astype("Int64")
    df["shadow_value"] = pd.to_numeric(df["directional_derivative"], errors="coerce")
    df = df[df["week"].isin(PLOT_WEEKS)].copy()
    df["date"] = week_to_date(df["week"].astype(int))
    df = df.sort_values(["zone", "week"]).reset_index(drop=True)

    return df


SV_LINTHRESH = SYMLOG_LINTHRESH


def load():
    curtail, shadow = {}, {}
    for h in HYDROGRAPHS:
        for label in aug.WTP_LABELS:
            df = aug.load_weekly_dataset("wmax", h, label)
            if df is not None:
                curtail[(h, label)] = df
            df = load_shadow_dataset(h, label)
            if df is not None:
                shadow[(h, label)] = df
    return curtail, shadow


def af_axis(ax, forward, inverse, linthresh, label):
    sec = ax.secondary_yaxis("right", functions=(forward, inverse))
    sec_lin = forward(linthresh)
    sec.set_yscale("symlog", linthresh=sec_lin)
    first = 10.0 ** np.ceil(np.log10(sec_lin))
    sec.yaxis.set_major_locator(FixedLocator([0.0] + list(first * 10.0 ** np.arange(0, 8))))
    sec.yaxis.set_minor_locator(NullLocator())
    sec.set_ylabel(label)


def main():
    curtail, shadow = load()
    colors = aug.get_palette_colors()

    aug_max = max(
        np.nanmax(df[aug.zone_column(df, "augmentation", z)].to_numpy(float))
        for df in curtail.values()
        for z in ZONES
        if aug.zone_column(df, "augmentation", z)
    )
    sv_max = max(np.nanmax(df["shadow_value"].to_numpy(float)) for df in shadow.values())
    aug_ylim = (-0.2 * AUG_LINTHRESH, 2.5 * max(aug_max, 1.0))
    sv_ylim = (-0.2 * SV_LINTHRESH, 2.5 * max(sv_max, 1.0))

    fig, axes = plt.subplots(len(ZONES), 2, figsize=(7.5, 4.9), sharex=True)
    for row, zone in enumerate(ZONES):
        ax_a, ax_s = axes[row]
        for h in HYDROGRAPHS:
            for label in aug.WTP_LABELS:
                df = curtail.get((h, label))
                col = aug.zone_column(df, "augmentation", zone) if df is not None else None
                if col:
                    ax_a.plot(df["date"], df[col], color=colors[label], linestyle=STYLES[h], alpha=0.95)
                df = shadow.get((h, label))
                if df is not None:
                    dfz = df[df["zone"] == zone]
                    ax_s.plot(dfz["date"], dfz["shadow_value"], color=colors[label], linestyle=STYLES[h], alpha=0.95)

        for ax, lin, ylim in ((ax_a, AUG_LINTHRESH, aug_ylim), (ax_s, SV_LINTHRESH, sv_ylim)):
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.set_yscale("symlog", linthresh=lin)
            ax.set_ylim(*ylim)
            ax.yaxis.set_minor_locator(NullLocator())

        mid = zone == "DP"
        ax_a.set_ylabel(f"Curtailment (cfs-week)\n{zone}" if mid else diversion_label(zone))
        ax_s.set_ylabel("Shadow value ($/cfs-week)" if mid else "")
        af_axis(ax_a, aug.cfs_week_to_af, aug.af_to_cfs_week, AUG_LINTHRESH, "(AF)" if mid else "")
        af_axis(
            ax_s,
            dollars_per_cfs_week_to_dollars_per_af,
            dollars_per_af_to_dollars_per_cfs_week,
            SV_LINTHRESH,
            "($/AF)" if mid else "",
        )

    t = next(iter(curtail.values()))["date"]
    for ax in axes[-1]:
        ax.set_xlim(t.min(), t.max())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        ax.set_xlabel("Date")

    handles = [Line2D([0], [0], color=colors[l], label=WTP_DISPLAY_LABELS.get(l, l)) for l in aug.WTP_LABELS]
    handles += [Line2D([0], [0], color="0.2", linestyle=STYLES[h], label=HYDROGRAPH_LABELS[h]) for h in HYDROGRAPHS]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.2,
        fontsize=FONT["legend_entry"],
    )

    fig.tight_layout(rect=[0, 0.07, 1, 0.94])
    fig.subplots_adjust(hspace=0.2, wspace=0.55)
    top = axes[0, 0].get_position().y1
    add_group_bracket(fig, [axes[0, 0]], "Weekly curtailment", y=top + 0.045)
    add_group_bracket(fig, [axes[0, 1]], "Shadow value", y=top + 0.045)

    out = os.path.join(aug.PLOTS_PATH, "figure_6_wmax.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to: {out}")


if __name__ == "__main__":
    main()
