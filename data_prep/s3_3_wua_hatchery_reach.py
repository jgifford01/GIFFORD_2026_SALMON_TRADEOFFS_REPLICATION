"""WUA curve for the Icicle historical channel (RIHC).

See Section 3.3 and Table A5.
"""

from __future__ import annotations

import pandas as pd

from paths import INPUTS

EES_PATH = INPUTS / "wua_icicle.csv"
OUTPUT_PATH = INPUTS / "wua_icicle_hc.csv"

# Structure 2 flow (cfs) and 2013 study WUA (m^2 per 1,000 ft): Chinook columns of Tables 11 and 14.
STRUCTURE2_CFS = [
    20,
    30,
    40,
    50,
    60,
    70,
    80,
    90,
    100,
    120,
    140,
    160,
    180,
    200,
    250,
    300,
    350,
    400,
    450,
    500,
    550,
    600,
    650,
    700,
    750,
    800,
    850,
    900,
    950,
    1000,
    1050,
    1100,
    1150,
    1200,
    1250,
    1300,
    1350,
    1400,
    1450,
    1500,
]
SPAWNING_2013 = [
    51,
    97,
    144,
    184,
    217,
    243,
    265,
    283,
    294,
    305,
    307,
    305,
    303,
    300,
    289,
    278,
    265,
    253,
    242,
    231,
    220,
    208,
    195,
    182,
    167,
    151,
    138,
    126,
    118,
    111,
    105,
    101,
    97,
    94,
    90,
    88,
    84,
    81,
    79,
    77,
]
REARING_2013 = [
    323,
    438,
    523,
    584,
    631,
    666,
    691,
    710,
    726,
    745,
    751,
    745,
    733,
    718,
    680,
    637,
    597,
    585,
    563,
    542,
    520,
    495,
    480,
    472,
    449,
    433,
    421,
    411,
    408,
    400,
    390,
    383,
    376,
    376,
    373,
    370,
    367,
    366,
    362,
    356,
]
NONLIMITING = 1e20  # Egg_to_Fry and Overwinter capacity is not flow-limited


def ees_peak(column: str) -> float:
    values = pd.read_csv(EES_PATH, encoding="utf-8-sig")[column]
    return float(pd.to_numeric(values.astype(str).str.replace(",", ""), errors="coerce").max())


def build_table() -> pd.DataFrame:
    spawning_peak, rearing_peak = ees_peak("Chinook_Spawning"), ees_peak("Chinook_Rearing")
    table = pd.DataFrame(
        {
            "CFS": [0] + STRUCTURE2_CFS,
            "Chinook_Spawning": [0.0] + [w / max(SPAWNING_2013) * spawning_peak for w in SPAWNING_2013],
            "Chinook_Rearing": [0.0] + [w / max(REARING_2013) * rearing_peak for w in REARING_2013],
            "Chinook_Egg_to_Fry": NONLIMITING,
            "Chinook_Overwinter": NONLIMITING,
        }
    )
    return table


def main() -> None:
    table = build_table()
    table.to_csv(OUTPUT_PATH, index=False)
    peaks = table.loc[table[["Chinook_Spawning", "Chinook_Rearing"]].idxmax(), ["CFS"]].to_numpy().ravel()
    print(f"Wrote {OUTPUT_PATH}: peaks at {peaks[0]} cfs (spawning) and {peaks[1]} cfs (rearing)")


if __name__ == "__main__":
    main()
