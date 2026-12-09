"""Download and build the weekly streamflow table.

See Section 3.2.

Usage:
    python -m data_prep.s3_2_hydrology_download [--download]
"""

from __future__ import annotations

import argparse
import re

import pandas as pd
import requests

from paths import SWE_DIR

RAW_DIR = SWE_DIR / "raw"
COMBINED_PATH = SWE_DIR / "combined_swe_flow.csv"

ECY_URL = "https://apps.ecology.wa.gov/ContinuousFlowAndWQ/StationData/Prod/{sid}/{sid}_{year}_DSG_DV.txt"
ECY_STATIONS = {"peshastin": "45F070", "chumstick": "45C060", "mission": "45E070"}
ECY_FILES = {
    "peshastin": "peshastin_flow_data_2003_2024.csv",
    "chumstick": "chumstick_flow_data_2003_2024.csv",
    "mission": "mission_creek_flow_2003_2024.csv",
}
ECY_YEARS = range(2003, 2025)
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0"}  # the Ecology server rejects requests without one

SNOTEL_TRIPLET = "1171:WA:SNTL"
SNOTEL_URL = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/data"
USGS_SITES = {"plain": "12457000", "icicle": "12458000"}
START, END = "1983-10-01", "2024-09-30"
# USFWS ServCat (reference 188755) download ids for Snow Creek daily mean discharge, by water year.
FWS_SNOW_URL = "https://iris.fws.gov/APPS/ServCat/DownloadFile/{file_id}?Reference=188755"
FWS_SNOW_FILE_IDS = {wy: 289791 + (wy - 2010) for wy in range(2010, 2025)} | {2025: 300475}
SNOW_RAW = "fws_snow_creek_daily.csv"
SNOW_WEEKLY_PATH = SWE_DIR / "snow_creek_weekly.csv"
MAX_GAP_DAYS = 31
COLUMNS = [
    "SWE_inches",
    "discharge_plain",
    "discharge_icicle",
    "discharge_peshastin",
    "discharge_chumstick",
    "discharge_mission",
]

_DATE = re.compile(r"^\d{2}/\d{2}/\d{4}")
_TIME = re.compile(r"^\d{1,2}:\d{2}")


# ----------------------------------------------------------------------------- downloads
def download_ecology(sid: str) -> pd.DataFrame:
    """Daily flow from Ecology water-year files; days without a flow value are omitted."""
    rows = []
    for year in ECY_YEARS:
        response = requests.get(ECY_URL.format(sid=sid, year=year), headers=HTTP_HEADERS, timeout=60)
        if response.status_code != 200:
            print(f"  Ecology {sid} {year}: HTTP {response.status_code}")
            continue
        for line in response.text.splitlines():
            if not _DATE.match(line):
                continue
            tokens = line.split()
            if len(tokens) > 1 and _TIME.match(tokens[1]):
                tokens = [tokens[0]] + tokens[2:]  # older layout: date, time, flow, quality
            if len(tokens) < 3:  # "date <quality code>": no measurement
                continue
            try:
                flow = float(tokens[1].replace(",", ""))
            except ValueError:
                continue
            rows.append((pd.to_datetime(tokens[0], format="%m/%d/%Y"), flow))
    daily = pd.DataFrame(rows, columns=["Date", "Flow_cfs"])
    # consecutive water-year files can both contain Oct 1
    return daily.groupby("Date", as_index=False)["Flow_cfs"].mean()


def download_fws_snow() -> pd.DataFrame:
    """Daily mean Snow Creek discharge from the USFWS water-year files."""
    rows = []
    for water_year, file_id in FWS_SNOW_FILE_IDS.items():
        response = requests.get(FWS_SNOW_URL.format(file_id=file_id), headers=HTTP_HEADERS, timeout=120)
        if response.status_code != 200:
            print(f"  USFWS Snow Creek WY{water_year}: HTTP {response.status_code}")
            continue
        if f"WY{water_year}" not in response.headers.get("content-disposition", f"WY{water_year}"):
            raise ValueError(f"ServCat file {file_id} is not water year {water_year}.")
        for line in response.text.splitlines():
            if not _DATE.match(line):
                continue
            date, _, value = line.partition(",")
            try:
                rows.append((pd.to_datetime(date, format="%m/%d/%Y"), float(value)))
            except ValueError:
                continue
    daily = pd.DataFrame(rows, columns=["Date", "discharge"])
    return daily.groupby("Date", as_index=False)["discharge"].mean()


def download_snotel() -> pd.DataFrame:
    response = requests.get(
        SNOTEL_URL,
        timeout=120,
        params={
            "stationTriplets": SNOTEL_TRIPLET,
            "elements": "WTEQ",
            "duration": "DAILY",
            "beginDate": START,
            "endDate": END,
        },
    )
    response.raise_for_status()
    values = pd.DataFrame(response.json()[0]["data"][0]["values"])
    # AWDB dates the value at the end of the day; date it to the start of the next day.
    return pd.DataFrame(
        {"date": pd.to_datetime(values["date"]) + pd.Timedelta(days=1), "SWE_inches": pd.to_numeric(values["value"])}
    )


def download_usgs(site: str) -> pd.DataFrame:
    """Daily mean (UTC date) of instantaneous discharge, fetched by calendar year with retries."""
    from dataretrieval import nwis

    parts = []
    for year in range(int(START[:4]), int(END[:4]) + 1):
        start = max(f"{year}-01-01", START)
        end = min(f"{year + 1}-01-01", END)  # overlap one day; duplicates dropped below
        frame, last_error = None, None
        for _attempt in range(4):
            try:
                frame, _ = nwis.get_iv(sites=site, parameterCd="00060", start=start, end=end)
                break
            except Exception as exc:  # noqa: BLE001 - network or "no data" errors
                last_error = type(exc).__name__
                if "NoSites" in last_error or "ValueError" in last_error:
                    break
        if frame is None or frame.empty:
            if last_error:
                print(f"  USGS {site} {year}: {last_error}")
            continue
        column = [c for c in frame.columns if c.startswith("00060") and not c.endswith("_cd")][0]
        index = pd.to_datetime(frame.index, utc=True)
        parts.append(pd.Series(pd.to_numeric(frame[column], errors="coerce").to_numpy(), index=index))
    raw = pd.concat(parts)
    raw = raw[~raw.index.duplicated()]
    daily = raw.groupby(raw.index.date).mean()
    return pd.DataFrame({"date": pd.to_datetime(daily.index), "discharge": daily.to_numpy()})


def download_all() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, sid in ECY_STATIONS.items():
        print(f"Ecology {name} ({sid})")
        download_ecology(sid).to_csv(RAW_DIR / f"ecology_{name}_daily.csv", index=False)
    print(f"SNOTEL {SNOTEL_TRIPLET}")
    download_snotel().to_csv(RAW_DIR / "snotel_trinity_daily.csv", index=False)
    for name, site in USGS_SITES.items():
        print(f"USGS {name} ({site})")
        download_usgs(site).to_csv(RAW_DIR / f"usgs_{name}_daily.csv", index=False)
    print("USFWS Snow Creek (322503)")
    download_fws_snow().to_csv(RAW_DIR / SNOW_RAW, index=False)


# ----------------------------------------------------------------------------- build
def _interpolated(series: pd.Series) -> pd.Series:
    series = series.sort_index()
    full = series.reindex(pd.date_range(series.index.min(), series.index.max()))
    return full.interpolate(method="time", limit=MAX_GAP_DAYS, limit_area="inside")


def build_combined() -> pd.DataFrame:
    def read(name, value_col):
        frame = pd.read_csv(RAW_DIR / name, parse_dates=[0])
        return frame.set_index(frame.columns[0])[value_col]

    daily = {
        "SWE_inches": read("snotel_trinity_daily.csv", "SWE_inches"),
        "discharge_plain": read("usgs_plain_daily.csv", "discharge"),
        "discharge_icicle": read("usgs_icicle_daily.csv", "discharge"),
    }
    for name in ECY_STATIONS:
        flow = read(f"ecology_{name}_daily.csv", "Flow_cfs")
        daily[f"discharge_{name}"] = flow
        # cleaned daily station file
        flow.rename("Flow_cfs").rename_axis("Date").reset_index().assign(
            Date=lambda d: d["Date"].dt.strftime("%Y-%m-%d")
        ).to_csv(SWE_DIR / ECY_FILES[name], index=False)

    merged = pd.DataFrame({col: _interpolated(s) for col, s in daily.items()})
    merged = merged.loc[START:END].dropna()
    merged["year"] = merged.index.year
    merged["week"] = (merged.index.dayofyear - 1) // 7 + 1
    weekly = merged.groupby(["year", "week"], as_index=False)[COLUMNS].mean()
    weekly.to_csv(COMBINED_PATH, index=False)
    print(
        f"Wrote {COMBINED_PATH.relative_to(SWE_DIR.parents[1])}: {len(weekly)} weeks, "
        f"{weekly['year'].min()}-{weekly['year'].max()}"
    )
    return weekly


def build_snow_weekly() -> pd.DataFrame:
    """Weekly mean Snow Creek discharge on the same week definition as the other gauges.

    Interior gaps of at most MAX_GAP_DAYS are interpolated as for the other stations; longer
    gaps stay missing here and are filled in data_prep/s3_2_inflow.py only for the selected water years.
    """
    frame = pd.read_csv(RAW_DIR / SNOW_RAW, parse_dates=["Date"]).set_index("Date")["discharge"]
    daily = _interpolated(frame).dropna().rename("discharge_snow").to_frame()
    daily["year"] = daily.index.year
    daily["week"] = (daily.index.dayofyear - 1) // 7 + 1
    weekly = daily.groupby(["year", "week"], as_index=False)["discharge_snow"].mean()
    weekly.to_csv(SNOW_WEEKLY_PATH, index=False)
    print(f"Wrote {SNOW_WEEKLY_PATH.relative_to(SWE_DIR.parents[1])}: {len(weekly)} weeks")
    return weekly


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--download", action="store_true", help="Re-download all raw series first (~40 min).")
    args = parser.parse_args()
    if args.download or not (RAW_DIR / "usgs_icicle_daily.csv").exists():
        download_all()
    elif not (RAW_DIR / SNOW_RAW).exists():
        print("USFWS Snow Creek (322503)")
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        download_fws_snow().to_csv(RAW_DIR / SNOW_RAW, index=False)
    build_combined()
    build_snow_weekly()


if __name__ == "__main__":
    main()
