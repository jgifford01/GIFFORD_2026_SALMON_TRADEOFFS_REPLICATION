"""CropSyst hay curtailment cost coefficients.

See Appendix A.5 (Eq. A19) and Table A8.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from paths import ALFALFA_DIR, CROP_MARKET_DIR

CROPSYST_PATH = ALFALFA_DIR / "wenatchee_alfalfa_grass.csv"
ALFALFA_PRICES_PATH = CROP_MARKET_DIR / "alfalfa_prices.csv"
PAUSE_DAYS = 15
PERIODS = ("May H1", "May H2", "Jun H1", "Jun H2", "Jul H1", "Jul H2", "Aug H1", "Aug H2")


def cpi_factor_2024() -> float:
    """2024-dollar adjustment (the 'factor' row of alfalfa_prices.csv)."""
    raw = pd.read_csv(ALFALFA_PRICES_PATH, header=None, dtype=str)
    row = raw[raw.apply(lambda r: r.str.strip().eq("factor").any(), axis=1)]
    if row.empty:
        raise ValueError("CPI 'factor' row not found in alfalfa_prices.csv")
    return float(pd.to_numeric(row.iloc[0], errors="coerce").dropna().iloc[-1])


def volume_cfs_week(avg_cfs: pd.Series) -> pd.Series:
    """Curtailed volume (cfs-weeks) of a pause with average curtailed flow ``avg_cfs``."""
    return avg_cfs * PAUSE_DAYS / 7.0


def load_pauses() -> pd.DataFrame:
    """Pause simulations with positive curtailed volume (zero and negative losses kept)."""
    data = pd.read_csv(CROPSYST_PATH)
    data = data[(data["streamflow_aug_mm"] > 0) & data["simulation"].isin(PERIODS)].copy()
    data["loss_2024"] = data["Revenue_loss"] * cpi_factor_2024()
    data["volume_cfs_week"] = volume_cfs_week(data["streamflow_aug_cfs"])
    return data


def estimate(data: pd.DataFrame | None = None) -> pd.DataFrame:
    """Through-origin OLS slope per half-month, with standard errors clustered by grid cell."""
    data = load_pauses() if data is None else data
    rows = {}
    for period in PERIODS:
        d = data[data["simulation"] == period]
        x, y = d["volume_cfs_week"].to_numpy(), d["loss_2024"].to_numpy()
        xx = float(x @ x)
        slope = float(x @ y / xx)  # OLS through the origin
        score = pd.Series(x * (y - slope * x)).groupby(d["Grid_Number"].to_numpy()).sum()
        g = len(score)
        se = float(np.sqrt(g / (g - 1) * float(score @ score)) / xx)
        rows[period] = {"slope": slope, "se_cluster": se, "n": len(x), "clusters": g}
    return pd.DataFrame(rows).T


def alfalfa_costs() -> pd.Series:
    """Cost per cfs-week by half-month pause period (2024 $)."""
    return estimate()["slope"].astype(float).rename("ALF_GH")


if __name__ == "__main__":
    if CROPSYST_PATH.exists():
        print(alfalfa_costs().round(2).to_string())
    else:
        print("Skipped: the CropSyst simulations in data/raw/ag_model are not included.")
