"""Build data/model_inputs/fixed_withdrawals_by_hydrograph.csv.

See Section 3.4 and Table A3.

Usage:
    python -m data_prep.s3_4_fixed_withdrawals [--write]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from model.ag_opportunity_cost import diversion_bound_lookup_dict
from model.settings import DECISION_WEEKS
from paths import INPUTS

DIVERSIONS_PATH = INPUTS / "district_diversions_2013_2017.csv"
HATCHERY_PATH = INPUTS / "hatchery_surface_supply.csv"
OUTPUT_PATH = INPUTS / "fixed_withdrawals_by_hydrograph.csv"

RECORD_YEAR = {"medoid": "mean", "drought": 2015}  # "mean": 2013-2017 average
N_WEEKS = 52
YEAR = 2001  # any non-leap year; dates are day-of-year only
AF_PER_CFS_DAY = 1.98347

COIC_CFS = 8.0  # COIC's 12 cfs right less ~4 cfs leased to the hatchery
COIC_SEASON = (pd.Timestamp(YEAR, 4, 1), pd.Timestamp(YEAR, 10, 15))
HATCHERY_RIGHT_CFS = 42.0
HATCHERY_FULL_RIGHT = (pd.Timestamp(YEAR, 7, 20), pd.Timestamp(YEAR, 9, 30))

CROP_DUTY_NODE = {"IPID": "DI1", "PID": "DP"}


def week_days(week: int) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(YEAR, 1, 1) + pd.Timedelta(days=7 * (week - 1)), periods=7)


def daily_district_series(district: str, record_year: int) -> pd.Series:
    """Recorded diversion (cfs) by day: zero before the record starts, NaN after it ends."""
    table = pd.read_csv(DIVERSIONS_PATH, comment="#")
    table = table[table["district"] == district]
    year_cols = [c for c in table.columns if c.isdigit()]
    daily = pd.Series(0.0, index=pd.date_range(pd.Timestamp(YEAR, 1, 1), pd.Timestamp(YEAR, 12, 31)))
    for _, row in table.iterrows():
        start, end = pd.Timestamp(f"{YEAR}-{row['start']}"), pd.Timestamp(f"{YEAR}-{row['end']}")
        n_days = (end - start).days + 1
        value = np.nan if record_year == "mean" else row[str(record_year)]
        if pd.isna(value):
            value = pd.to_numeric(row[year_cols], errors="coerce").mean()
        if row["quantity"] == "volume_af":
            cfs = float(value) / AF_PER_CFS_DAY / n_days
        elif row["quantity"] == "mean_cfs":
            cfs = float(value)
        else:
            raise ValueError(row["quantity"])
        daily[start:end] = cfs
    last = max(pd.Timestamp(f"{YEAR}-{e}") for e in table["end"])
    daily[last + pd.Timedelta(days=1) :] = np.nan
    return daily


def hatchery_daily() -> pd.Series:
    monthly = pd.read_csv(HATCHERY_PATH, comment="#").set_index("month")["icicle_cfs"]
    days = pd.date_range(pd.Timestamp(YEAR, 1, 1), pd.Timestamp(YEAR, 12, 31))
    daily = pd.Series(monthly.reindex(days.month).to_numpy(dtype=float), index=days)
    daily[HATCHERY_FULL_RIGHT[0] : HATCHERY_FULL_RIGHT[1]] = HATCHERY_RIGHT_CFS
    return daily


def build_table() -> pd.DataFrame:
    hatchery = hatchery_daily()
    coic = pd.Series(0.0, index=hatchery.index)
    coic[COIC_SEASON[0] : COIC_SEASON[1]] = COIC_CFS
    rows = []
    for hydrograph, record_year in RECORD_YEAR.items():
        recorded = {d: daily_district_series(d, record_year) for d in CROP_DUTY_NODE}
        for week in range(1, N_WEEKS + 1):
            days = week_days(week)
            doy = days[0].dayofyear
            row = {"hydrograph": hydrograph, "record_year": record_year, "week": week}
            for district, node in CROP_DUTY_NODE.items():
                crop = float(diversion_bound_lookup_dict(doy)[node]) if week in DECISION_WEEKS else 0.0
                daily = recorded[district][days]
                if daily.isna().any():  # after the record: duty uncapped
                    row[f"{node}_recorded"] = np.nan
                    row[node] = 0.0
                    row[f"{node}_ag_cap"] = np.nan
                    row[f"{node}_agmax_total"] = crop
                    continue
                total = float(daily.mean())
                row[f"{node}_recorded"] = total
                row[node] = max(total - crop, 0.0)
                row[f"{node}_ag_cap"] = min(crop, total) if week in DECISION_WEEKS else np.nan
                row[f"{node}_agmax_total"] = row[node] + (min(crop, total) if week in DECISION_WEEKS else 0.0)
            row["DI2"] = float(coic[days].mean())
            row["HI"] = float(hatchery[days].mean())
            rows.append(row)
    return pd.DataFrame(rows)[
        [
            "hydrograph",
            "record_year",
            "week",
            "DI1",
            "DI2",
            "DP",
            "HI",
            "DI1_ag_cap",
            "DP_ag_cap",
            "DI1_agmax_total",
            "DP_agmax_total",
            "DI1_recorded",
            "DP_recorded",
        ]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help=f"Write {OUTPUT_PATH.name}.")
    args = parser.parse_args()
    table = build_table()
    show = table[table["week"].between(14, 42)]
    print(
        show.pivot(index="week", columns="hydrograph", values=["DI1", "DP", "DP_ag_cap", "DP_agmax_total", "HI"])
        .round(1)
        .to_string()
    )
    if args.write:
        table.round(4).to_csv(OUTPUT_PATH, index=False)
        print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
