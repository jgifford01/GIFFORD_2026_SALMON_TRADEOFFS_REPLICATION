"""W-max curtailment data for Figures 6 and 8."""

import os
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex

from analysis.s4_1_policies import DECISION_WEEKS, WTP_CASES
from model.settings import AF_PER_CFS_WEEK
from paths import FIGURES, WTP_DIR

DATA_PATH = str(WTP_DIR)
PLOTS_PATH = str(FIGURES)

WTP_LABELS = list(WTP_CASES)
LABEL_TO_SUFFIX = {label: label for label in WTP_LABELS}
WTP_VALUES = dict(WTP_CASES)

PLOT_WEEKS = list(DECISION_WEEKS)
BASE_DATE = pd.Timestamp("2025-01-01")
# Linear region of the symlog curtailment axis (cfs-week).
SYMLOG_LINTHRESH_CFS_WEEK = 0.1

STYLE_MAP = {"medoid": "-", "drought": "--"}


def week_to_date(week_series):
    return BASE_DATE + pd.to_timedelta((week_series - 1) * 7, unit="D")


def cfs_week_to_af(x):
    return x * AF_PER_CFS_WEEK


def af_to_cfs_week(x):
    return x / AF_PER_CFS_WEEK


def get_palette_colors():
    cmap = plt.get_cmap("viridis")
    palette = cmap(np.linspace(0.15, 0.9, len(WTP_LABELS)))
    return dict(zip(WTP_LABELS, [to_hex(color) for color in palette]))


def zone_column(df, prefix, zone):
    for candidate in (f"{prefix}_{zone}", f"{prefix}_{zone.replace('1', '')}"):
        if candidate in df.columns:
            return candidate
    return None


# WTP output loader


def candidate_files(policy, hydrograph, suffix, wtp_val):
    exact_name = os.path.join(DATA_PATH, f"season_weekly_{policy}_{hydrograph}_{suffix}_{wtp_val:.2f}.csv")
    wildcard_name = os.path.join(DATA_PATH, f"season_weekly_{policy}_{hydrograph}_{suffix}_*.csv")
    return [exact_name, *sorted(glob(wildcard_name))]


def load_weekly_dataset(policy, hydrograph, label):
    suffix = LABEL_TO_SUFFIX[label]
    wtp_val = WTP_VALUES[label]

    for path in candidate_files(policy, hydrograph, suffix, wtp_val):
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["date"] = week_to_date(df["week"])
            return df[df["week"].isin(PLOT_WEEKS)].copy()

    print("Warning: missing file for " f"policy={policy}, hydrograph={hydrograph}, label={label}")
    return None
