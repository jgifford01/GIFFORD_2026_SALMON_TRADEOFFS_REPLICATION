"""Temperature-dependent survival by hydrograph.

See Section 3.3.

Usage:
    python -m data_prep.s3_3_temperature [--download]
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
import requests

from paths import INFLOW_DIR, INPUTS, SWE_DIR

ECY_TEMP_URL = "https://apps.ecology.wa.gov/ContinuousFlowAndWQ/StationData/Prod/{sid}/{sid}_{year}_WTM_DV.txt"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0"}  # the Ecology server rejects requests without one
STATIONS = {"icicle": "45B070", "peshastin": "45F070"}
SPAWNER_COUNTS = {"icicle": 116.0, "peshastin": 31.0}

RAW_DIR = SWE_DIR / "raw"
TRACE_PATH = INFLOW_DIR / "weekly_medoid_trace.csv"
OUTPUT_PATH = INPUTS / "survival_by_hydrograph.csv"

WATER_YEAR_START_WEEK = 43  # must match data_prep/s3_2_inflow.py
PRESPAWN_WINDOW = ((8, 1), (9, 30))  # Aug 1 - Sep 30
INCUBATION_WINDOW = ((8, 15), (5, 31))  # Aug 15 - May 31 (wraps the calendar)
MIN_WINDOW_COVERAGE = 0.9  # share of window days that must have data

_DATE = re.compile(r"^\d{2}/\d{2}/\d{4}")


# ----------------------------------------------------------------------------- data
def _download_station_year(sid: str, year: int) -> pd.Series:
    """Daily mean temperature from one Ecology water-year file (empty if unavailable)."""
    response = requests.get(ECY_TEMP_URL.format(sid=sid, year=year), headers=HTTP_HEADERS, timeout=60)
    if response.status_code != 200:
        print(f"  Ecology {sid} WY{year}: HTTP {response.status_code}")
        return pd.Series(dtype=float)
    rows = []
    for line in response.text.splitlines():
        if not _DATE.match(line):
            continue
        tokens = line.split()
        if len(tokens) < 3:  # "date <quality code>": no measurement
            continue
        try:
            rows.append((pd.to_datetime(tokens[0], format="%m/%d/%Y"), float(tokens[1])))
        except ValueError:
            continue
    return pd.Series(dict(rows), dtype=float)


def station_temperatures(site: str, water_years, download: bool = False) -> pd.Series:
    """Daily mean temperature for ``site`` covering the given Ecology water years (cached)."""
    sid = STATIONS[site]
    cache = RAW_DIR / f"ecology_{site}_temperature_daily.csv"
    cached = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    if cache.exists() and not download:
        frame = pd.read_csv(cache, parse_dates=["Date"])
        cached = frame.set_index("Date")["Temp_C"]
    # Ecology water year of each cached day (Oct 1 starts the next water year)
    have = set(np.where(cached.index.month >= 10, cached.index.year + 1, cached.index.year))
    parts = [cached]
    for year in sorted(set(water_years)):
        if download or year not in have:
            parts.append(_download_station_year(sid, year))
    daily = pd.concat(parts)
    daily = daily[~daily.index.duplicated(keep="last")].sort_index()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    daily.rename("Temp_C").rename_axis("Date").reset_index().to_csv(cache, index=False)
    return daily


def model_water_year(dates: pd.DatetimeIndex) -> np.ndarray:
    """Water year the inflow builder assigns to each date (week >= 43 -> next year)."""
    week = (dates.dayofyear - 1) // 7 + 1
    return np.where(week >= WATER_YEAR_START_WEEK, dates.year + 1, dates.year)


def hydrograph_water_years() -> dict:
    """{hydrograph: water year} as recorded in the exported inflow trace."""
    trace = pd.read_csv(TRACE_PATH)
    drought_cols = [c for c in trace.columns if c.startswith("discharge_icicle_dry_")]
    if len(drought_cols) != 1:
        raise ValueError(f"Expected one drought trace column in {TRACE_PATH}.")
    return {"medoid": int(trace["water_year"].dropna().max()), "drought": int(drought_cols[0].rsplit("_", 1)[-1])}


# ----------------------------------------------------------------------------- Shiraz
def prespawning_survival(t_pre: float) -> float:
    if t_pre < 16.0:
        return 1.0
    if t_pre < 22.6:
        return 1.0 - 0.15 * (t_pre - 16.0)
    return 0.01


def incubation_survival(t_inc: float) -> float:
    if t_inc < 1.3:
        return 0.01
    if t_inc < 4.7:
        return 0.273 * t_inc - 0.342
    if t_inc < 14.3:
        return 0.94
    if t_inc < 18.1:
        return -0.245 * t_inc + 4.44
    return 0.01


def _window_mask(dates: pd.DatetimeIndex, window) -> np.ndarray:
    (m0, d0), (m1, d1) = window
    key = dates.month * 100 + dates.day
    start, end = m0 * 100 + d0, m1 * 100 + d1
    return (key >= start) & (key <= end) if start <= end else (key >= start) | (key <= end)


def _window_mean(temps: pd.Series, window, label: str) -> float:
    mask = _window_mask(temps.index, window)
    expected = int(_window_mask(pd.date_range("2001-01-01", "2001-12-31"), window).sum())
    values = temps[mask].dropna()
    if len(values) < MIN_WINDOW_COVERAGE * expected:
        raise ValueError(f"{label}: only {len(values)} of {expected} days have temperature data.")
    return float(values.mean())


# ----------------------------------------------------------------------------- build
def build_survival_table(download: bool = False) -> pd.DataFrame:
    years = hydrograph_water_years()
    needed = {wy for wy in years.values()} | {wy + 1 for wy in years.values()}
    weights = {site: n / sum(SPAWNER_COUNTS.values()) for site, n in SPAWNER_COUNTS.items()}
    rows = []
    for hydrograph, water_year in years.items():
        row = {"hydrograph": hydrograph, "water_year": water_year}
        spawning = egg_to_fry = 0.0
        for site in STATIONS:
            temps = station_temperatures(site, needed, download=download)
            temps = temps[model_water_year(temps.index) == water_year]
            t_pre = _window_mean(temps, PRESPAWN_WINDOW, f"{site} WY{water_year} prespawn")
            t_inc = _window_mean(temps, INCUBATION_WINDOW, f"{site} WY{water_year} incubation")
            p_pre, p_inc = prespawning_survival(t_pre), incubation_survival(t_inc)
            row.update(
                {
                    f"{site}_T_pre": t_pre,
                    f"{site}_P_prespawn": p_pre,
                    f"{site}_T_inc": t_inc,
                    f"{site}_P_incubation": p_inc,
                }
            )
            spawning += weights[site] * p_pre
            egg_to_fry += weights[site] * p_inc
        row.update({"Spawning": spawning, "Egg_to_Fry": egg_to_fry})
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--download", action="store_true", help="Refresh cached Ecology temperature files.")
    args = parser.parse_args()
    table = build_survival_table(download=args.download)
    table.to_csv(OUTPUT_PATH, index=False)
    print(table.round(3).to_string(index=False))
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
