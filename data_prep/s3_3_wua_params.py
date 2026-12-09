"""Fit WUA curves.

See Eq. 6, Section 3.3 and Table A5.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


from paths import INPUTS  # noqa: E402

DEFAULT_LOOKUP_DIR = INPUTS
DEFAULT_OUTPUT = DEFAULT_LOOKUP_DIR / "wua_param.csv"

WUA_FILES = {
    "RW1": "wua_rw1.csv",
    "RW2": "wua_rw2.csv",
    "RW3": "wua_rw3.csv",
    "RI": "wua_icicle.csv",
    "RP": "wua_peshastin.csv",
    "RIHC": "wua_icicle_hc.csv",  # Icicle historical channel (RHC), built by data_prep/s3_3_wua_hatchery_reach.py
}

STAGES = ("Spawning", "Rearing")

PARAMETER_ORDER = (
    "Chinook_Spawning_p",
    "Chinook_Spawning_W_max",
    "Chinook_Spawning_q_sat",
    "Chinook_Rearing_p",
    "Chinook_Rearing_W_max",
    "Chinook_Rearing_q_sat",
)


def numeric_column(df: pd.DataFrame, column: str, source: Path) -> np.ndarray:
    """Read a numeric column while accepting thousands separators."""
    if column not in df.columns:
        raise ValueError(f"{source} is missing required column {column!r}.")

    values = pd.to_numeric(df[column].astype(str).str.replace(",", "", regex=False), errors="coerce").to_numpy(
        dtype=float
    )

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{source} contains nonnumeric values in {column!r}.")

    return values


def wua_curve(q: np.ndarray, W_max: float, p: float, q_sat: float) -> np.ndarray:
    """Evaluate the bounded, increasing, concave WUA curve."""
    q = np.asarray(q, dtype=float)

    if W_max <= 0.0:
        raise ValueError("W_max must be positive.")

    if p <= 1.0:
        raise ValueError("p must exceed 1.")

    if q_sat <= 0.0:
        raise ValueError("q_sat must be positive.")

    # Normalize flow and cap at the empirical saturation point.
    normalized_flow = np.clip(q / q_sat, 0.0, 1.0)

    return float(W_max) * (1.0 - np.power(1.0 - normalized_flow, float(p)))


def fit_increasing_limb(q: np.ndarray, wua: np.ndarray) -> dict[str, float]:
    """Fix W_max and q_sat at observed values and estimate p > 1."""
    q = np.asarray(q, dtype=float)
    wua = np.asarray(wua, dtype=float)

    if q.ndim != 1 or wua.ndim != 1 or q.shape != wua.shape:
        raise ValueError("CFS and WUA must be one-dimensional arrays of equal length.")

    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(wua)):
        raise ValueError("CFS and WUA values must be finite.")

    if q.size < 2:
        raise ValueError("At least two CFS observations are required.")

    if np.any(q < 0.0):
        raise ValueError("CFS values must be nonnegative.")

    if np.any(np.diff(q) <= 0.0):
        raise ValueError("CFS values must be strictly increasing.")

    if np.any(wua < 0.0):
        raise ValueError("WUA values must be nonnegative.")

    if not np.isclose(q[0], 0.0) or not np.isclose(wua[0], 0.0):
        raise ValueError("The fitted WUA curve must begin at (0, 0).")

    # np.argmax returns the first occurrence of the global maximum.
    argmax = int(np.argmax(wua))

    q_fit = q[: argmax + 1]
    wua_fit = wua[: argmax + 1]

    if q_fit.size < 2 or q_fit[-1] <= 0.0 or wua_fit[-1] <= 0.0:
        raise ValueError("The fitted limb requires positive flow and WUA observations.")

    # Empirical saturation parameters.
    W_max = float(wua_fit[-1])
    q_sat = float(q_fit[-1])

    # Scale to [0, 1] for numerical stability.
    scaled_q = q_fit / q_sat
    scaled_wua = wua_fit / W_max

    # Parameterize p = 1 + exp(eta), guaranteeing p > 1.
    def residual(eta: np.ndarray) -> np.ndarray:
        p = 1.0 + float(np.exp(eta[0]))

        fitted = 1.0 - np.power(1.0 - scaled_q, p)

        return fitted - scaled_wua

    best_result = None

    # Multiple deterministic starting values are inexpensive for this
    # one-parameter nonlinear least-squares problem.
    for p_start in (1.01, 1.05, 1.10, 1.25, 1.50, 2.00, 3.00, 5.00, 10.00, 30.00):
        eta_start = np.log(p_start - 1.0)

        result = least_squares(
            residual,
            x0=np.array([eta_start]),
            bounds=(np.array([np.log(1e-10)]), np.array([np.log(1e4)])),
            max_nfev=100_000,
        )

        if not result.success:
            continue

        sum_squared_error = float(np.dot(result.fun, result.fun))

        if best_result is None or sum_squared_error < best_result[0]:
            best_result = (sum_squared_error, result)

    if best_result is None:
        raise RuntimeError("Concave WUA estimation failed from every starting value.")

    _, result = best_result

    p = 1.0 + float(np.exp(result.x[0]))

    fitted = wua_curve(q_fit, W_max=W_max, p=p, q_sat=q_sat)

    residual_sum_squares = float(np.sum((fitted - wua_fit) ** 2))

    total_sum_squares = float(np.sum((wua_fit - np.mean(wua_fit)) ** 2))

    rmse = float(np.sqrt(np.mean((fitted - wua_fit) ** 2)))

    r_squared = float(1.0 - residual_sum_squares / total_sum_squares) if total_sum_squares > 0.0 else np.nan

    return {"p": p, "W_max": W_max, "q_sat": q_sat, "n": int(q_fit.size), "rmse": rmse, "r_squared": r_squared}


def estimate_parameters(lookup_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate all location-stage curves and return parameters and diagnostics."""
    parameter_values: dict[str, dict[str, float]] = {parameter: {} for parameter in PARAMETER_ORDER}

    diagnostics = []

    for location, filename in WUA_FILES.items():
        source = lookup_dir / filename

        df = pd.read_csv(source, encoding="utf-8-sig")

        q = numeric_column(df, "CFS", source)

        for stage in STAGES:
            column = f"Chinook_{stage}"

            wua = numeric_column(df, column, source)

            estimate = fit_increasing_limb(q, wua)

            parameter_values[f"{column}_p"][location] = estimate["p"]

            parameter_values[f"{column}_W_max"][location] = estimate["W_max"]

            parameter_values[f"{column}_q_sat"][location] = estimate["q_sat"]

            diagnostics.append({"location": location, "stage": stage, **estimate})

    parameters = pd.DataFrame.from_dict(parameter_values, orient="index")

    parameters.index.name = "parameter"

    parameters = parameters.loc[list(PARAMETER_ORDER), list(WUA_FILES)]

    return (parameters, pd.DataFrame(diagnostics))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=("Estimate bounded, concave Chinook WUA curve parameters."))

    parser.add_argument(
        "--lookup-dir",
        type=Path,
        default=DEFAULT_LOOKUP_DIR,
        help=("Directory containing the source WUA tables " f"(default: {DEFAULT_LOOKUP_DIR})."),
    )

    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help=("Parameter CSV to write " f"(default: {DEFAULT_OUTPUT}).")
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    parameters, diagnostics = estimate_parameters(args.lookup_dir.resolve())

    output = args.output.resolve()

    output.parent.mkdir(parents=True, exist_ok=True)

    parameters.to_csv(output, float_format="%.15g")

    display = diagnostics.copy()

    display["p"] = display["p"].map(lambda value: f"{value:.8g}")

    display["W_max"] = display["W_max"].map(lambda value: f"{value:.8g}")

    display["q_sat"] = display["q_sat"].map(lambda value: f"{value:.8g}")

    display["rmse"] = display["rmse"].map(lambda value: f"{value:.6g}")

    display["r_squared"] = display["r_squared"].map(lambda value: (f"{value:.6f}" if np.isfinite(value) else "NA"))

    print(display.to_string(index=False))

    print(f"\nSaved WUA parameters to: {output}")


if __name__ == "__main__":
    main()
