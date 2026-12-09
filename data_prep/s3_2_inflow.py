"""Build the medoid and drought hydrographs.

See Section 3.2.
"""

import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Settings
WATER_YEAR_START_WEEK = 43  # model week 43 (Oct 22), after the rearing period ends
# Centered moving-average window (weeks) for the exported model inflows.
SMOOTH_WINDOW = 1  # Use the weekly traces without a moving average.


# Peshastin reconstruction
# The Peshastin gauge (Ecology 45F070, RM 1.4) sits below the PID diversion
# (RM 2.4), so natural inflow is measured flow + PID's withdrawal. The add-back
# is the model's own Ag-max withdrawal at DP for the hydrograph (fixed remainder
# + capped crop duty = PID's recorded diversion; data_prep/s3_4_fixed_withdrawals.py),
# so without smoothing it recovers the gauge flow below DP under Ag-max.
from paths import INFLOW_DIR, SWE_DIR  # noqa: E402
from model.network import agmax_total_withdrawal  # noqa: E402


def peshastin_withdrawal(hydrograph: str, week: int) -> float:
    """PID's Ag-max withdrawal (cfs) in calendar week ``week`` for ``hydrograph``."""
    return agmax_total_withdrawal(hydrograph, int(week), "DP")


# Snow Creek
# The USGS Icicle gauge (12458000) is above Snow Creek. Snow Creek (natural flow
# plus the hatchery's Snow/Nada Lake releases) is gauged by USFWS at its mouth
# and enters the network as its own inflow (node XS).
SNOW_COL = "discharge_snow"
SNOW_WEEKLY_PATH = SWE_DIR / "snow_creek_weekly.csv"


def attach_snow_creek(trace: pd.DataFrame, water_year: int) -> pd.DataFrame:
    """Add weekly Snow Creek flow for the weeks of ``trace`` (calendar year + week).

    Weeks missing from the USFWS record are filled by linear interpolation along
    the water year; the filled weeks are reported.
    """
    snow = pd.read_csv(SNOW_WEEKLY_PATH)
    out = trace.merge(snow, on=["year", "week"], how="left")
    ordered = out.sort_values("water_year_week")
    missing = ordered.loc[ordered[SNOW_COL].isna(), "week"].tolist()
    if len(missing) == len(ordered):
        raise ValueError(f"No Snow Creek data for water year {water_year}.")
    filled = ordered[SNOW_COL].interpolate(limit_direction="both")
    out.loc[ordered.index, SNOW_COL] = filled.to_numpy()
    if missing:
        print(f"Snow Creek WY{water_year}: interpolated {len(missing)} weeks without data: {missing}")
    return out


# Smoothing
def smooth_hydrograph(x: np.ndarray, window: int = 3, preserve_total: bool = True) -> np.ndarray:
    """Centered moving-average smoother for weekly hydrographs."""
    x = np.asarray(x, dtype=float)

    if window < 1:
        raise ValueError("window must be >= 1")
    if window % 2 == 0:
        raise ValueError("window must be odd")

    y = pd.Series(x).rolling(window=window, center=True, min_periods=1).mean().to_numpy()

    y = np.maximum(y, 0.0)

    if preserve_total and y.sum() > 0:
        y = y * (x.sum() / y.sum())

    return y


DRY_WATER_YEAR = 2015


# Week cleaning
def enforce_52_week_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop week 53 and any week values outside 1-52.
    """
    out = df.copy()

    n_week53 = int((out["week"] == 53).sum())
    if n_week53 > 0:
        print(f"Warning: Dropping {n_week53} rows with calendar week 53.")
        out = out.loc[out["week"] != 53].copy()

    invalid_mask = ~out["week"].between(1, 52)
    n_invalid = int(invalid_mask.sum())
    if n_invalid > 0:
        print(f"Warning: Dropping {n_invalid} rows with invalid week values outside 1-52.")
        out = out.loc[~invalid_mask].copy()

    return out.sort_values(["year", "week"]).reset_index(drop=True)


# Water years
def add_water_year_columns(df: pd.DataFrame, start_week: int = 43) -> pd.DataFrame:
    """
    Add water_year and water_year_week columns.

    If week >= start_week, assign to next labeled water year,
    consistent with hydrologic-year labeling by ending year.
    """
    out = df.copy()

    out["water_year"] = np.where(out["week"] >= start_week, out["year"] + 1, out["year"]).astype(int)

    out["water_year_week"] = np.where(
        out["week"] >= start_week, out["week"] - start_week + 1, out["week"] + (52 - start_week + 1)
    ).astype(int)

    return out


# Medoid water-year selection
def select_medoid_water_year(df: pd.DataFrame, target_cols: List[str]) -> Tuple[int, List[int], pd.DataFrame]:
    """Select the observed water year whose full multivariate weekly hydrograph is most central among all complete water years."""
    water_year_weeks = list(range(1, 53))

    # Average duplicate weeks
    df_agg = df.groupby(["water_year", "water_year_week"], as_index=False)[target_cols].mean()

    # Keep only complete 52-week water years
    counts = df_agg.groupby("water_year")["water_year_week"].nunique()
    complete_wy = sorted(counts[counts == 52].index.tolist())

    if not complete_wy:
        raise ValueError("No complete 52-week water years found after aggregation.")

    df_complete = df_agg[df_agg["water_year"].isin(complete_wy)].copy()

    # Build one wide hydrograph vector per water year
    wide_parts = []
    for col in target_cols:
        pivot = df_complete.pivot(index="water_year", columns="water_year_week", values=col).reindex(
            index=complete_wy, columns=water_year_weeks
        )
        pivot.columns = [f"{col}_wyw{int(w)}" for w in pivot.columns]
        wide_parts.append(pivot)

    wide = pd.concat(wide_parts, axis=1).dropna(axis=0).sort_index()

    if wide.empty:
        raise ValueError("No complete water-year traces remain after reshaping.")

    # Standardize feature-by-feature so large tributaries do not dominate
    X = wide.to_numpy(dtype=float)
    mu = X.mean(axis=0)
    sigma = X.std(axis=0, ddof=0)
    sigma[sigma == 0] = 1.0
    Z = (X - mu) / sigma

    # Pairwise Euclidean distances
    diff = Z[:, None, :] - Z[None, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=2))

    total_dist = dist.sum(axis=1)
    medoid_pos = int(np.argmin(total_dist))
    medoid_water_year = int(wide.index[medoid_pos])

    diagnostics = (
        pd.DataFrame({"water_year": wide.index.astype(int), "total_distance_to_all_water_years": total_dist})
        .sort_values("total_distance_to_all_water_years")
        .reset_index(drop=True)
    )

    return medoid_water_year, water_year_weeks, diagnostics


# Plot
def plot_medoid_trace(
    lookup: pd.DataFrame,
    medoid_water_year: int,
    dry_water_year: int = DRY_WATER_YEAR,
    output_path: str = str(INFLOW_DIR / "weekly_medoid_trace_plot.png"),
) -> None:
    """
    Plot the exported medoid and dry-year traces.
    Uses calendar week on the x-axis because the biology model
    runs on calendar weeks 1..52.
    """
    medoid_cols = [c for c in lookup.columns if c.endswith("_medoid")]

    fig, ax = plt.subplots(figsize=(13, 8))

    for med_col in medoid_cols:
        base = med_col.replace("_medoid", "")
        dry_col = f"{base}_dry_2015"

        (medoid_line,) = ax.plot(
            lookup["week"], lookup[med_col], linewidth=2, label=f"{base} medoid (WY {medoid_water_year})"
        )

        if dry_col in lookup.columns:
            ax.plot(
                lookup["week"],
                lookup[dry_col],
                linestyle="--",
                linewidth=2,
                color=medoid_line.get_color(),
                label=f"{base} dry {dry_water_year}",
            )

    ax.set_xlabel("Calendar week")
    ax.set_ylabel("Discharge")
    ax.set_title("Representative medoid hydrograph and observed dry-year hydrograph")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print(f"Medoid trace plot saved to {output_path}")


# Build
def build_medoid_trace(
    file_path: str,
    water_year_start_week: int = WATER_YEAR_START_WEEK,
    smooth_window: int = SMOOTH_WINDOW,
    dry_water_year: int = DRY_WATER_YEAR,
) -> pd.DataFrame:
    # Load raw data
    df = pd.read_csv(file_path)

    # Enforce strict 52-week calendar before any downstream processing
    df = enforce_52_week_calendar(df)

    # Reconstruct natural Peshastin inflow (medoid record year)
    # The same weekly add-back applies to every year, so it does not affect the
    # standardized medoid selection; the drought trace is re-based below.
    df["discharge_peshastin"] = df["discharge_peshastin"] + df["week"].apply(
        lambda week: peshastin_withdrawal("medoid", week)
    )

    # Add water-year indexing
    df = add_water_year_columns(df, start_week=water_year_start_week)

    # Save the full reconstructed data
    corrected_path = str(SWE_DIR / "combined_swe_flow_corrected.csv")
    os.makedirs(os.path.dirname(corrected_path), exist_ok=True)
    df.to_csv(corrected_path, index=False)

    # Flow variables only, no SWE
    target_cols = [
        "discharge_icicle",
        "discharge_plain",
        "discharge_chumstick",
        "discharge_peshastin",
        "discharge_mission",
    ]

    # Optional duplicate check in water-year space
    dups = (
        df.groupby(["water_year", "water_year_week"])
        .size()
        .reset_index(name="n")
        .query("n > 1")
        .sort_values(["water_year", "water_year_week"])
    )
    if not dups.empty:
        print(
            f"Warning: Found {len(dups)} duplicate water_year-week cells. Averaging duplicates before medoid selection."
        )

    # Choose medoid water year
    medoid_water_year, wy_weeks, diagnostics = select_medoid_water_year(df, target_cols)

    def build_calendar_trace(selected_water_year: int) -> pd.DataFrame:
        trace = (
            df.loc[
                df["water_year"] == selected_water_year, ["year", "week", "water_year", "water_year_week"] + target_cols
            ]
            .groupby(["water_year", "water_year_week"], as_index=False)
            .agg({"year": "first", "week": "first", **{col: "mean" for col in target_cols}})
            .reset_index(drop=True)
        )

        if trace["water_year_week"].nunique() != 52:
            raise ValueError(f"Selected water year {selected_water_year} is not complete in water-year space.")

        trace = (
            trace.groupby("week", as_index=False)
            .agg(
                {
                    "year": "first",
                    "water_year": "first",
                    "water_year_week": "first",
                    **{col: "mean" for col in target_cols},
                }
            )
            .sort_values("week")
            .reset_index(drop=True)
        )

        missing_weeks = sorted(set(range(1, 53)) - set(trace["week"]))
        duplicate_weeks = trace.loc[trace["week"].duplicated(), "week"].tolist()

        if missing_weeks:
            raise ValueError(f"Selected water year {selected_water_year} is missing calendar weeks: {missing_weeks}")
        if duplicate_weeks:
            raise ValueError(
                f"Selected water year {selected_water_year} has duplicated calendar weeks: {duplicate_weeks}"
            )
        if len(trace) != 52:
            raise ValueError(
                f"Expected 52 calendar weeks in selected water year {selected_water_year}, got {len(trace)}."
            )

        return trace

    medoid_trace = attach_snow_creek(build_calendar_trace(medoid_water_year), medoid_water_year)
    dry_trace = attach_snow_creek(build_calendar_trace(dry_water_year), dry_water_year)
    # Drought trace: add back PID's drought-year withdrawal instead of the medoid's.
    dry_trace["discharge_peshastin"] += dry_trace["week"].apply(
        lambda week: peshastin_withdrawal("drought", week) - peshastin_withdrawal("medoid", week)
    )
    # Snow Creek is exported for simulation but is not a medoid-selection feature
    # (its record has long gaps, which would drop whole water years from selection).
    export_cols = target_cols + [SNOW_COL]

    print("Saved calendar weeks:", medoid_trace["week"].tolist())

    # Simulation columns (identity when smooth_window == 1)
    for col in export_cols:
        medoid_vals = medoid_trace[col].astype(float).to_numpy()
        dry_vals = dry_trace[col].astype(float).to_numpy()

        medoid_trace[f"{col}_medoid"] = smooth_hydrograph(medoid_vals, window=smooth_window, preserve_total=True)

        medoid_trace[f"{col}_dry_2015"] = smooth_hydrograph(dry_vals, window=smooth_window, preserve_total=True)

    output_cols = ["year", "week", "water_year", "water_year_week"]
    for col in export_cols:
        output_cols.extend([f"{col}_medoid", f"{col}_dry_2015"])

    lookup = medoid_trace[output_cols].copy()

    # Check before writing
    final_missing = sorted(set(range(1, 53)) - set(lookup["week"]))
    final_dups = sorted(lookup.loc[lookup["week"].duplicated(), "week"].tolist())
    if final_missing or final_dups or lookup["week"].nunique() != 52:
        raise ValueError(
            f"Output weekly_medoid_trace.csv must contain exactly one row for each calendar week 1..52. "
            f"Missing: {final_missing}. Duplicates: {final_dups}."
        )

    # Save outputs
    os.makedirs(INFLOW_DIR, exist_ok=True)

    trace_path = str(INFLOW_DIR / "weekly_medoid_trace.csv")
    lookup.to_csv(trace_path, index=False)

    diag_path = str(INFLOW_DIR / "weekly_medoid_diagnostics.csv")
    diagnostics.to_csv(diag_path, index=False)

    print(f"Corrected full data saved to {corrected_path}")
    print(f"Representative medoid water year selected: {medoid_water_year}")
    print(f"Representative dry water year selected: {dry_water_year}")
    print(f"Weekly medoid trace saved to {trace_path}")
    print(f"Medoid diagnostics saved to {diag_path}")

    plot_medoid_trace(lookup, medoid_water_year=medoid_water_year, dry_water_year=dry_water_year)

    return lookup


if __name__ == "__main__":
    file_path = str(SWE_DIR / "combined_swe_flow.csv")
    build_medoid_trace(
        file_path=file_path,
        water_year_start_week=WATER_YEAR_START_WEEK,
        smooth_window=SMOOTH_WINDOW,
        dry_water_year=DRY_WATER_YEAR,
    )
