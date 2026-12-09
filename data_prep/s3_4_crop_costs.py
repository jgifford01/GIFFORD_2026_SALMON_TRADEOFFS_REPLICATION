"""Build data/model_inputs/ac_lookup.csv: full-curtailment cost by crop and week.

See Section 3.4 and Appendix A.5.

Usage:
    python -m data_prep.s3_4_crop_costs [--write]
"""

from __future__ import annotations

import argparse
import copy
import functools
import json
import math
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from data_prep.a5_hay_costs import CROPSYST_PATH, alfalfa_costs
from model.settings import DECISION_WEEKS
from paths import ALFALFA_DIR, CROP_MARKET_DIR, FRUIT_DIR, INPUTS

POSTHARVEST_LOSS_SHARE = 0.01
HARVEST_END = pd.Timestamp("2001-09-07")  # last Ebel observation (fraction = 1)
CHERRY_HARVEST_END = pd.Timestamp("2001-07-29")  # end of a model week (Jul 23-29)
APPLE_HARVEST_END = HARVEST_END  # Sep 7
STRETCH_START = pd.Timestamp("2001-05-28")  # start of the first week with fruit curtailment
HARVEST_ENDS = {"APPLE": APPLE_HARVEST_END, "PEAR": HARVEST_END, "CHERRY": CHERRY_HARVEST_END}
HAY_POSTHARVEST_START = pd.Timestamp("2001-09-01")
FRUIT_FIRST_DAY = pd.Timestamp("2001-06-01")
YEAR = 2001  # any non-leap year; dates are day-of-year only
SEASON_END = pd.Timestamp(YEAR, 1, 1) + pd.Timedelta(days=7 * max(DECISION_WEEKS) - 1)
OUTPUT_PATH = INPUTS / "ac_lookup.csv"
DUTY_OUTPUT_PATH = INPUTS / "crop_duty.csv"
REVENUE_OUTPUT_PATH = INPUTS / "crop_revenue.csv"
LB_PER_ACRE_PER_KG_PER_HA = 2.20462 / 2.47105
# Scalar and schedule inputs extracted from the workbooks and CropSyst coefficients, so the
# cost table can be rebuilt (sensitivity, pear ratio) where the raw sources are not available.
COST_INPUTS_PATH = INPUTS / "crop_cost_inputs.json"

QUARTER_LABELS = {"Q1": (1, 8), "Q2": (9, 15), "Q3": (16, 23), "Q4": (24, 31)}
MONTHS = {
    "MAY": 5,
    "JUNE": 6,
    "JUN": 6,
    "JUL": 7,
    "JULY": 7,
    "AUG": 8,
    "SEP": 9,
    "SEPTEMBER": 9,
    "OCT": 10,
    "OCTOBER": 10,
}


# ----------------------------------------------------------------------------- workbook inputs
def _quarter_duty(rows) -> dict:
    """{(month, quarter): duty} from ("JUNE Q1", duty) style rows."""
    out = {}
    for label, duty in rows:
        if label is None or duty is None:
            continue
        month, quarter = str(label).upper().split()
        out[(MONTHS[month], quarter)] = float(duty)
    return out


def _cells(ws, label_col, value_col, rows):
    return [(ws.cell(r, label_col).value, ws.cell(r, value_col).value) for r in rows]


def _fruit_inputs_from_workbooks() -> dict:
    apple_ws = openpyxl.load_workbook(FRUIT_DIR / "apple_value.xlsx", data_only=True)["averaged"]
    dates = [apple_ws.cell(1, c).value for c in range(4, 12)]  # Jun 1 ... Sep 7
    fractions = [float(apple_ws.cell(5, c).value) for c in range(4, 12)]
    ratio = float(openpyxl.load_workbook(FRUIT_DIR / "pear_value.xlsx", data_only=True)["Lopez paper"]["F7"].value)
    pear_ws = openpyxl.load_workbook(FRUIT_DIR / "pear_value.xlsx", data_only=True)["MC"]
    cherry_ws = openpyxl.load_workbook(FRUIT_DIR / "cherry_value.xlsx", data_only=True)["Sheet1"]
    return {
        "observations": pd.Series(fractions, index=[pd.Timestamp(YEAR, d.month, d.day) for d in dates]),
        "lopez_ratio": ratio,
        "APPLE": {
            "price": float(apple_ws["I63"].value),
            "yield": float(apple_ws["I64"].value),
            "duty": _quarter_duty(
                _cells(apple_ws, 3, 4, range(69, 83))
                + _cells(apple_ws, 3, 4, range(85, 92))
            ),
        },
        "PEAR": {
            "price": float(pear_ws["J11"].value),
            "yield": float(pear_ws["J12"].value),
            "duty": _quarter_duty(
                _cells(pear_ws, 4, 5, range(17, 31))
                + _cells(pear_ws, 8, 9, range(41, 48))
            ),
        },
        "CHERRY": {
            "price": float(cherry_ws["L13"].value),
            "yield": float(cherry_ws["L14"].value),
            "duty": _quarter_duty(
                _cells(cherry_ws, 6, 7, range(19, 33))
                + _cells(cherry_ws, 10, 11, range(46, 53))
            ),
        },
    }


def _hay_postharvest_from_workbook() -> dict:
    ws = openpyxl.load_workbook(ALFALFA_DIR / "alfalfa_post_harvest.xlsx", data_only=True)["Sheet1"]
    return {
        "price": float(ws["B1"].value),
        "yield": float(ws["B2"].value),
        "duty": _quarter_duty(_cells(ws, 6, 8, range(10, 18))),
    }


def _raw_sources_available() -> bool:
    books = [FRUIT_DIR / b for b in ("apple_value.xlsx", "pear_value.xlsx", "cherry_value.xlsx")]
    return all(p.exists() for p in books + [ALFALFA_DIR / "alfalfa_post_harvest.xlsx", CROPSYST_PATH])


def _encode_duty(duty: dict) -> dict:
    return {f"{month}-{quarter}": value for (month, quarter), value in duty.items()}


def _decode_duty(duty: dict) -> dict:
    out = {}
    for key, value in duty.items():
        month, quarter = key.split("-")
        out[(int(month), quarter)] = float(value)
    return out


@functools.lru_cache(maxsize=1)
def _cost_inputs() -> dict:
    """Workbook and CropSyst inputs, read from the raw sources or, without them, from COST_INPUTS_PATH."""
    if _raw_sources_available():
        return {
            "fruit": _fruit_inputs_from_workbooks(),
            "hay_postharvest": _hay_postharvest_from_workbook(),
            "hay_inseason": alfalfa_costs(),
        }
    data = json.loads(COST_INPUTS_PATH.read_text())
    fruit = data["fruit"]
    fruit["observations"] = pd.Series(
        [v for _, v in fruit["observations"]], index=[pd.Timestamp(f"{YEAR}-{d}") for d, _ in fruit["observations"]]
    )
    for crop in ("APPLE", "PEAR", "CHERRY"):
        fruit[crop]["duty"] = _decode_duty(fruit[crop]["duty"])
    hay = data["hay_postharvest"]
    hay["duty"] = _decode_duty(hay["duty"])
    return {"fruit": fruit, "hay_postharvest": hay, "hay_inseason": pd.Series(data["hay_inseason"], name="ALF_GH")}


def load_fruit_inputs() -> dict:
    return copy.deepcopy(_cost_inputs()["fruit"])


def load_hay_postharvest() -> dict:
    return copy.deepcopy(_cost_inputs()["hay_postharvest"])


def write_cost_inputs() -> None:
    inputs = _cost_inputs()
    fruit = copy.deepcopy(inputs["fruit"])
    fruit["observations"] = [[d.strftime("%m-%d"), float(v)] for d, v in fruit["observations"].items()]
    for crop in ("APPLE", "PEAR", "CHERRY"):
        fruit[crop]["duty"] = _encode_duty(fruit[crop]["duty"])
    hay = copy.deepcopy(inputs["hay_postharvest"])
    hay["duty"] = _encode_duty(hay["duty"])
    payload = {"fruit": fruit, "hay_postharvest": hay, "hay_inseason": inputs["hay_inseason"].astype(float).to_dict()}
    COST_INPUTS_PATH.write_text(json.dumps(payload, indent=2) + "\n")


# ----------------------------------------------------------------------------- revenue
# Workbook cells holding the yield (lb/acre) and price (2024 $/lb) behind each fruit crop's
# weekly cost sheet (Table 4).
FRUIT_SOURCES = {
    "PEAR": ("pear_value.xlsx", "MC", "J12", "J11"),
    "APPLE": ("apple_value.xlsx", "averaged", "I64", "I63"),
    "CHERRY": ("cherry_value.xlsx", "Sheet1", "L14", "L13"),
}

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def _sheet_values(path: Path, sheet: str) -> dict[str, str]:
    """Cached cell values of one sheet (stdlib only)."""
    with zipfile.ZipFile(path) as book:
        shared = ["".join(n.itertext()) for n in ET.fromstring(book.read("xl/sharedStrings.xml")).findall("m:si", _NS)]
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        targets = {rel.get("Id"): rel.get("Target") for rel in rels}
        match = [s for s in workbook.find("m:sheets", _NS) if s.get("name") == sheet]
        if not match:
            raise KeyError(f"Sheet '{sheet}' not found in {path.name}")
        root = ET.fromstring(book.read(f"xl/{targets[match[0].get(_REL)].replace('/xl/', '')}"))
    values = {}
    for cell in root.iter(f"{{{_NS['m']}}}c"):
        node = cell.find("m:v", _NS)
        if node is not None and node.text is not None:
            values[cell.get("r")] = shared[int(node.text)] if cell.get("t") == "s" else node.text
    return values


def _alfalfa_yield_and_price() -> tuple[float, float]:
    yields = pd.read_csv(ALFALFA_DIR / "wenatchee_alfalfa_grass.csv")["WM_yield_kgha"]
    yield_lb_acre = float(pd.to_numeric(yields, errors="coerce").mean()) * LB_PER_ACRE_PER_KG_PER_HA
    prices = pd.read_csv(CROP_MARKET_DIR / "alfalfa_prices.csv", header=None, dtype=str)
    row = prices[prices.apply(lambda r: r.str.contains("average 2019-2024", na=False).any(), axis=1)]
    if row.empty:
        raise ValueError("2019-2024 average alfalfa price not found")
    return yield_lb_acre, float(pd.to_numeric(row.iloc[0], errors="coerce").dropna().iloc[-1])


def yields_and_prices() -> dict[str, tuple[float, float]]:
    out = {}
    for crop, (book, sheet, yield_cell, price_cell) in FRUIT_SOURCES.items():
        values = _sheet_values(FRUIT_DIR / book, sheet)
        out[crop] = (float(values[yield_cell]), float(values[price_cell]))
    out["ALFALFA"] = _alfalfa_yield_and_price()
    return out


def build_revenue_table() -> pd.DataFrame:
    """Yield and price by crop (Table 4)."""
    rows = [(crop, y, p) for crop, (y, p) in yields_and_prices().items()]
    return pd.DataFrame(rows, columns=["crop", "yield_lb_per_acre", "price_usd_per_lb"])


# ----------------------------------------------------------------------------- pieces
def t_index(day: pd.Timestamp) -> float:
    return 1.0 + (day - pd.Timestamp(YEAR, 5, 1)).days / 7.0


def fit_apple_curve(observations: pd.Series) -> tuple[float, float]:
    """OLS fit of f = a ln(t) + b to the dated observations."""
    x = np.log([t_index(d) for d in observations.index])
    a, b = np.polyfit(x, observations.to_numpy(dtype=float), 1)
    return float(a), float(b)


def harvest_time(t: float, harvest_end: pd.Timestamp) -> float:
    """Map a crop's t onto the fitted curve's clock so the curve reaches 1 at that crop's harvest end."""
    one = pd.Timedelta(days=1)
    t_start = t_index(STRETCH_START)
    t_crop, t_fit = t_index(harvest_end + one), t_index(HARVEST_END + one)
    if t <= t_start:
        return t
    return t_start + (t - t_start) * (t_fit - t_start) / (t_crop - t_start)


def cherry_time(t: float) -> float:
    return harvest_time(t, CHERRY_HARVEST_END)


def _quarter(day: pd.Timestamp) -> tuple[int, str]:
    for quarter, (first, last) in QUARTER_LABELS.items():
        if first <= day.day <= last:
            return day.month, quarter
    raise ValueError(day)


def daily_duty(duty: dict, day: pd.Timestamp) -> float:
    return float(duty.get(_quarter(day), np.nan))


def postharvest_cost(crop: dict, start: pd.Timestamp, share: float) -> float:
    """Constant $/cfs-week: share of next season's revenue over in-season postharvest duty."""
    # Quarter-month duties are treated as weekly rates (cfs-week/acre per week), as in the
    # weekly duty below, so the season total adds each day's rate / 7.
    days = pd.date_range(start, SEASON_END)
    total = sum(crop["duty"].get(_quarter(d), 0.0) for d in days) / 7.0
    return share * crop["price"] * crop["yield"] / total


# ----------------------------------------------------------------------------- table
def build_table(
    share: float = POSTHARVEST_LOSS_SHARE,
    pear_ratio: float | None = None,
    fruit_price_scale: float = 1.0,
    hay_scale: float = 1.0,
) -> pd.DataFrame:
    """Weekly costs. Sensitivity runs can override the López pear/apple ratio r (``pear_ratio``),
    scale tree-fruit prices (``fruit_price_scale``) and scale the in-season hay coefficients (``hay_scale``)."""
    fruit = load_fruit_inputs()
    if pear_ratio is not None:
        fruit["lopez_ratio"] = float(pear_ratio)
    for crop in ("APPLE", "PEAR", "CHERRY"):
        fruit[crop]["price"] *= fruit_price_scale
    a, b = fit_apple_curve(fruit["observations"])
    curves = {
        "APPLE": lambda t: a * math.log(harvest_time(t, APPLE_HARVEST_END)) + b,
        "PEAR": lambda t: 1.0 - fruit["lopez_ratio"] * (1.0 - (a * math.log(t) + b)),
    }
    curves["CHERRY"] = lambda t: curves["PEAR"](cherry_time(t))
    post = {
        crop: postharvest_cost(fruit[crop], HARVEST_ENDS[crop] + pd.Timedelta(days=1), share)
        for crop in ("APPLE", "PEAR", "CHERRY")
    }
    hay = load_hay_postharvest()
    hay_post = postharvest_cost(hay, HAY_POSTHARVEST_START, share)
    hay_inseason = hay_scale * _cost_inputs()["hay_inseason"]  # $/cfs-week by "May H1" ... "Aug H2"

    rows = []
    for week in DECISION_WEEKS:
        start = pd.Timestamp(YEAR, 1, 1) + pd.Timedelta(days=7 * (week - 1))
        days = pd.date_range(start, periods=7)
        row = {"DATE": f"{start.day}-{start.strftime('%b')}"}
        for crop in ("APPLE", "PEAR", "CHERRY"):
            if days[-1] < FRUIT_FIRST_DAY:
                row[crop] = np.nan
                continue
            duty = np.mean([daily_duty(fruit[crop]["duty"], d) for d in days])
            harvest_days = [d for d in days if d <= HARVEST_ENDS[crop]]
            post_days = len(days) - len(harvest_days)
            dollars = 0.0
            if harvest_days:
                t0 = t_index(max(days[0], pd.Timestamp(YEAR, 5, 1)))
                t1 = t_index(harvest_days[-1] + pd.Timedelta(days=1))
                dollars += fruit[crop]["price"] * fruit[crop]["yield"] * (curves[crop](t1) - curves[crop](t0))
            dollars += post[crop] * duty * post_days / 7.0
            row[crop] = dollars / duty
        hay_values = []
        for d in days:
            if d >= HAY_POSTHARVEST_START:
                hay_values.append(hay_post)
            else:
                month = max(d.month, 5)
                half = "H1" if (d.month >= 5 and d.day <= 14) else "H2" if d.month >= 5 else "H1"
                hay_values.append(float(hay_inseason[f"{pd.Timestamp(YEAR, month, 1).strftime('%b')} {half}"]))
        row["ALF_GH"] = float(np.mean(hay_values))
        rows.append(row)
    table = pd.DataFrame(rows)[["DATE", "APPLE", "PEAR", "CHERRY", "ALF_GH"]]
    table.attrs.update(curve_a=a, curve_b=b, postharvest=post, hay_postharvest=hay_post)
    return table


def build_duty_table() -> pd.DataFrame:
    """Per-acre full duty (cfs per acre) of each tree-fruit crop by decision week."""
    fruit = load_fruit_inputs()
    rows = []
    for week in DECISION_WEEKS:
        start = pd.Timestamp(YEAR, 1, 1) + pd.Timedelta(days=7 * (week - 1))
        days = pd.date_range(start, periods=7)
        row = {"DATE": f"{start.day}-{start.strftime('%b')}"}
        for crop in ("APPLE", "PEAR", "CHERRY"):
            values = [daily_duty(fruit[crop]["duty"], d) for d in days]
            row[crop] = float(np.mean(values)) if all(np.isfinite(values)) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)[["DATE", "APPLE", "PEAR", "CHERRY"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help=f"Write {OUTPUT_PATH.name}.")
    args = parser.parse_args()
    table = build_table()
    print(f"Apple curve: f(t) = {table.attrs['curve_a']:.4f} ln(t) + {table.attrs['curve_b']:.4f}")
    print(
        "Postharvest $/cfs-week:",
        {k: round(v, 1) for k, v in table.attrs["postharvest"].items()},
        "hay",
        round(table.attrs["hay_postharvest"], 1),
    )
    print(table.round(2).to_string(index=False))
    if args.write:
        table.round(2).to_csv(OUTPUT_PATH, index=False)
        print(f"Wrote {OUTPUT_PATH}")
        build_duty_table().round(6).to_csv(DUTY_OUTPUT_PATH, index=False)
        print(f"Wrote {DUTY_OUTPUT_PATH}")
        if _raw_sources_available():
            build_revenue_table().to_csv(REVENUE_OUTPUT_PATH, index=False)
            print(f"Wrote {REVENUE_OUTPUT_PATH}")
            write_cost_inputs()
            print(f"Wrote {COST_INPUTS_PATH}")
        else:
            print(f"Kept {REVENUE_OUTPUT_PATH.name} and {COST_INPUTS_PATH.name}: the raw crop files are not included.")


if __name__ == "__main__":
    main()
