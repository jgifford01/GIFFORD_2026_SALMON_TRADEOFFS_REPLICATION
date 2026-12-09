"""Figure 3."""

import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist


from paths import FIGURES, INFLOW_DIR, SWE_DIR  # noqa: E402
from figures.style import FONT, apply_font_style

apply_font_style()
from model.benefit_functions import HabitatValuationModel_1000ft
from model.settings import DECISION_WEEKS
from model.inflows import FLOW_KEY_MAP  # gauge column -> network node

DATA_PATH = str(SWE_DIR / "combined_swe_flow_corrected.csv")
SNOW_DATA_PATH = SWE_DIR / "snow_creek_weekly.csv"
SNOW_COL = "discharge_snow"
# The medoid and drought lines are the model's own inputs (built by
# data_prep/s3_2_inflow.py: medoid water-year selection), so the figure always
# shows exactly the hydrographs the allocation model uses.
TRACE_PATH = str(INFLOW_DIR / "weekly_medoid_trace.csv")
OUTPUT_PATH = str(FIGURES / "figure_3_discharge.pdf")

MEDOID_SUFFIX = "_medoid"
DROUGHT_PREFIX = "_dry_"

SERIES = {
    "discharge_peshastin": ("#1f77b4", "Peshastin"),
    "discharge_plain": ("#d62728", "Plain"),
    "discharge_icicle": ("#9467bd", "Icicle"),
    "discharge_chumstick": ("#8c564b", "Chumstick"),
    "discharge_mission": ("#17becf", "Mission"),
    SNOW_COL: ("#2ca02c", "Snow Creek"),
}
JOINT_MEDOID_COLS = [variable for variable in SERIES if variable != SNOW_COL]


def summarize_week(group, scaled_data):
    """Return a joint weekly medoid and marginal percentile envelopes."""
    scaled_group = scaled_data.loc[group.index, JOINT_MEDOID_COLS]
    distances = cdist(scaled_group.values, scaled_group.values, metric="euclidean")
    medoid_row = group.iloc[distances.sum(axis=1).argmin()]

    summary = {}
    for variable in JOINT_MEDOID_COLS:
        summary[(variable, "medoid")] = medoid_row[variable]
        summary[(variable, "p10")] = group[variable].quantile(0.10)
        summary[(variable, "p25")] = group[variable].quantile(0.25)
        summary[(variable, "p75")] = group[variable].quantile(0.75)
        summary[(variable, "p90")] = group[variable].quantile(0.90)
    return pd.Series(summary)


def add_envelope(ax, dates, weekly, variable, color):
    center = weekly[(variable, "medoid")]
    p10 = weekly[(variable, "p10")]
    p25 = weekly[(variable, "p25")]
    p75 = weekly[(variable, "p75")]
    p90 = weekly[(variable, "p90")]

    ax.fill_between(dates, p10, p25, alpha=0.10, color=color, linewidth=0)
    ax.fill_between(dates, p25, center, alpha=0.20, color=color, linewidth=0)
    ax.fill_between(dates, center, p75, alpha=0.25, color=color, linewidth=0)
    ax.fill_between(dates, p75, p90, alpha=0.10, color=color, linewidth=0)


def add_period_marker(ax, start, end, y, label):
    """Draw a labeled date span at a fixed height in axes coordinates."""
    transform = ax.get_xaxis_transform()
    (line,) = ax.plot(
        [start, end],
        [y, y],
        transform=transform,
        color="black",
        linewidth=1,
        marker="|",
        markersize=8,
        markevery=[0, 1],
        clip_on=False,
        zorder=6,
    )
    text = ax.text(
        start + (end - start) / 2,
        y,
        label,
        transform=transform,
        color="black",
        fontsize=FONT["annotation"],
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        zorder=7,
    )
    line.set_in_layout(False)
    text.set_in_layout(False)


def main():
    data = pd.read_csv(DATA_PATH)

    # Standardize over the complete sample before finding each weekly joint medoid.
    joint_flows = data[JOINT_MEDOID_COLS]
    scaled_data = (joint_flows - joint_flows.mean()) / joint_flows.std(ddof=0).replace(0, 1)

    weekly = data.groupby("week").apply(summarize_week, scaled_data=scaled_data, include_groups=False)
    weekly = weekly.sort_index()
    weekly.columns = pd.MultiIndex.from_tuples(weekly.columns)

    # Snow Creek has a shorter record, so its band center is the weekly median, not the joint medoid.
    snow = pd.read_csv(SNOW_DATA_PATH).groupby("week")[SNOW_COL]
    for statistic, quantile in {"p10": 0.10, "p25": 0.25, "medoid": 0.50, "p75": 0.75, "p90": 0.90}.items():
        weekly[(SNOW_COL, statistic)] = snow.quantile(quantile).reindex(weekly.index)

    for variable in SERIES:
        for statistic in ["medoid", "p10", "p25", "p75", "p90"]:
            weekly[(variable, statistic)] = gaussian_filter1d(
                weekly[(variable, statistic)].to_numpy(dtype=float), sigma=1.5, mode="nearest"
            )

    trace = pd.read_csv(TRACE_PATH).set_index("week").reindex(weekly.index)
    reference = JOINT_MEDOID_COLS[0]
    drought_cols = [c for c in trace.columns if c.startswith(reference + DROUGHT_PREFIX)]
    if len(drought_cols) != 1:
        raise ValueError(f"Expected one drought column for {reference} in {TRACE_PATH}.")
    drought_suffix = drought_cols[0][len(reference) :]
    medoid_water_year = int(trace["water_year"].dropna().max())
    drought_water_year = int(drought_suffix[len(DROUGHT_PREFIX) :])

    medoid = pd.DataFrame({c: trace[c + MEDOID_SUFFIX] for c in SERIES})
    drought = pd.DataFrame({c: trace[c + drought_suffix] for c in SERIES})

    if medoid.isna().any().any() or drought.isna().any().any():
        raise ValueError(f"{TRACE_PATH} must contain every plotted week.")

    # Model week w starts on day 1 + 7(w - 1), the same calendar as the data.
    calendar_start = pd.Timestamp("2001-01-01")
    dates = calendar_start + pd.to_timedelta(7 * (weekly.index - 1), unit="D")

    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for variable, (color, _) in SERIES.items():
        add_envelope(ax, dates, weekly, variable, color)
        ax.plot(dates, drought[variable], color=color, linestyle="--", linewidth=1.5, alpha=0.55, zorder=3)
        ax.plot(dates, medoid[variable], color=color, linewidth=1.7, alpha=0.72, zorder=4)

    ax.set_ylabel("Streamflow (cfs)")
    ax.grid(visible=True, linestyle="--", linewidth=0.5, alpha=0.7)
    ax.set_yscale("symlog", linthresh=10)
    decades = range(1, 5)
    ax.set_yticks([0, *(10**n for n in decades)], ["0", *(rf"$10^{{{n}}}$" for n in decades)])
    # Leave room above the largest flows for the seasonal brackets.
    ax.set_ylim(0, 150_000)

    model = HabitatValuationModel_1000ft()
    periods = [("Irrigation Season", DECISION_WEEKS[0] - 1, len(DECISION_WEEKS), 0.95)]
    periods.extend(
        (f"{stage} Period", model._pooled_elapsed[stage].argmin(), model._pooled_duration[stage], y)
        for stage, y in (("Spawning", 0.88), ("Rearing", 0.81))
    )
    for label, start_week, duration, y in periods:
        start = calendar_start + pd.Timedelta(weeks=int(start_week))
        end = start + pd.Timedelta(weeks=int(duration))
        add_period_marker(ax, start, end, y, label)

    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.xaxis.set_minor_locator(mdates.DayLocator(bymonthday=[8, 23]))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_xlim(dates.min(), dates.max())

    legend_handles = [
        Patch(facecolor=color, alpha=0.35, label=f"{label} ({FLOW_KEY_MAP[variable]})")
        for variable, (color, label) in SERIES.items()
    ]
    legend_handles.extend(
        [
            Line2D([], [], color="black", alpha=0.72, label=f"Medoid (WY {medoid_water_year})"),
            Line2D([], [], color="black", linestyle="--", alpha=0.55, label=f"Drought (WY {drought_water_year})"),
        ]
    )
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=FONT["legend_entry"], frameon=False)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    fig.tight_layout(rect=[0, 0.15, 1, 1])
    fig.savefig(OUTPUT_PATH)
    plt.close(fig)


if __name__ == "__main__":
    main()
