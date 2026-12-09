"""Table 5 welfare results.

See Eqs. 23 and 29.
"""

from pathlib import Path

import pandas as pd

from analysis.s4_1_policies import OUTPUT_DIR, WTP_CASES
from model.ag_opportunity_cost import ACTIVE_AG_NODES
from model.settings import AF_PER_CFS_WEEK

DATA_DIR = Path(OUTPUT_DIR)
WTP_ORDER = {label: rank for rank, label in enumerate(WTP_CASES)}
POLICY_ORDER = {"agmax": 0, "mifr": 1, "nmax": 2, "wmax": 3}
TABLE_POLICIES = (
    "agmax",
    "nmax",
    "wmax",
    "mifr",
)  # policies in the main annual table; mifr from analysis/s4_1_policies.py
HYDROGRAPH_ORDER = {"medoid": 0, "drought": 1}
WTP_TOLERANCE = 1e-6

ALLOCATION_RULE_MAP = {"agmax": "Ag-max", "nmax": "N-max", "wmax": "W-max", "mifr": "MIFR"}

HYDROLOGY_MAP = {"medoid": r"$y^*$", "drought": r"$\underline{y}$"}

WTP_VALUES = dict(WTP_CASES)


def _maybe_float(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def _scenario_metadata_from_path(path: Path) -> tuple[str, str, str, float | None]:
    stem = path.stem
    prefix = "season_summary_"
    if stem.startswith(prefix):
        stem = stem[len(prefix) :]

    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Could not parse scenario metadata from {path.name}")

    policy, hydrograph = parts[:2]
    label_parts = parts[2:]
    wtp_value = _maybe_float(label_parts[-1])
    if wtp_value is not None:
        label_parts = label_parts[:-1]

    wtp_label = "_".join(label_parts)
    if not wtp_label:
        raise ValueError(f"Could not parse WTP label from {path.name}")

    return policy, hydrograph, wtp_label, wtp_value


def _scenario_parts_from_path(path: Path) -> tuple[str, str, str]:
    policy, hydrograph, wtp_label, _wtp_value = _scenario_metadata_from_path(path)
    return policy, hydrograph, wtp_label


def _is_current_wtp_output(path: Path, policies=TABLE_POLICIES) -> bool:
    policy, hydrograph, wtp_label, path_wtp_value = _scenario_metadata_from_path(path)
    if policy not in policies or hydrograph not in HYDROGRAPH_ORDER:
        return False
    expected_wtp_value = WTP_VALUES.get(wtp_label)
    if expected_wtp_value is None:
        return False
    if path_wtp_value is None:
        return True
    return abs(path_wtp_value - expected_wtp_value) <= WTP_TOLERANCE


def _allocation_rule_from_path(path: Path) -> str:
    policy, _hydrograph, _wtp_label = _scenario_parts_from_path(path)
    return ALLOCATION_RULE_MAP.get(policy, policy)


def _hydrology_scenario_from_path(path: Path) -> str:
    _policy, hydrograph, _wtp_label = _scenario_parts_from_path(path)
    return HYDROLOGY_MAP.get(hydrograph, hydrograph)


def _scenario_sort_key(path: Path) -> tuple[int, int, int]:
    policy, hydrograph, wtp_label = _scenario_parts_from_path(path)
    return (POLICY_ORDER.get(policy, 99), HYDROGRAPH_ORDER.get(hydrograph, 99), WTP_ORDER.get(wtp_label, 99))


def _load_summary_metrics(path: Path) -> dict:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Summary file is empty: {path}")

    row = df.iloc[0]
    return {
        "wtp_value": pd.to_numeric(row.get("WTP"), errors="coerce"),
        "gfr": pd.to_numeric(row["gains_from_reallocation"], errors="coerce"),
        "cost": pd.to_numeric(row["ag_opportunity_cost"], errors="coerce"),
    }


def _matching_reach_path(summary_path: Path) -> Path:
    return Path(str(summary_path).replace("season_summary_", "season_reach_"))


def _matching_weekly_path(summary_path: Path) -> Path:
    return Path(str(summary_path).replace("season_summary_", "season_weekly_"))


def _load_abundance_metrics(path: Path) -> dict:
    df = pd.read_csv(path)
    agmax_total_nstar = pd.to_numeric(df["agmax_total_Nstar"], errors="coerce").sum()
    total_nstar = pd.to_numeric(df["total_Nstar"], errors="coerce").sum()
    delta_total_nstar = pd.to_numeric(df["delta_total_Nstar"], errors="coerce").sum()

    pct_delta_total_nstar = 100 * delta_total_nstar / agmax_total_nstar if agmax_total_nstar != 0 else float("nan")

    return {
        "delta_abundance": delta_total_nstar,
        "pct_delta_abundance": pct_delta_total_nstar,
        "agmax_abundance": agmax_total_nstar,
        "abundance": total_nstar,
    }


def _load_augmentation_metrics(path: Path) -> dict:
    df = pd.read_csv(path)
    augmentation_cols = [col for col in df.columns if col.startswith("augmentation_")]
    if not augmentation_cols:
        raise ValueError(f"No augmentation columns found in weekly file: {path}")

    total_cfs_week = df[augmentation_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum().sum()

    return {"total_augmentation_cfs_week": total_cfs_week, "total_augmentation_af": total_cfs_week * AF_PER_CFS_WEEK}


def _pct_attainable_abundance_gain(
    gain: float, data_dir: Path, hydrograph: str, wtp_label: str, wtp_value: float
) -> float:
    """Compare the gain above Ag-max with the matching N-max gain."""
    path = data_dir / f"season_reach_nmax_{hydrograph}_{wtp_label}_{wtp_value:.2f}.csv"
    if not path.exists():
        return float("nan")
    nmax_gain = _load_abundance_metrics(path)["delta_abundance"]
    return 100 * gain / nmax_gain if nmax_gain > 0 else float("nan")


def _agmax_withdrawals_cfs_week(path: Path) -> float:
    columns = [f"actual_diversion_{node}" for node in ACTIVE_AG_NODES]
    weekly = pd.read_csv(path, usecols=["is_decision_week", *columns])
    return weekly.loc[weekly.is_decision_week.eq(1), columns].sum().sum()


def build_gfr_table(data_dir: Path = DATA_DIR, policies=TABLE_POLICIES) -> pd.DataFrame:
    summary_files = sorted(
        (path for path in data_dir.glob("season_summary_*.csv") if _is_current_wtp_output(path, policies)),
        key=_scenario_sort_key,
    )

    records = []
    for summary_path in summary_files:
        policy, hydrograph, wtp_label = _scenario_parts_from_path(summary_path)
        allocation_rule = _allocation_rule_from_path(summary_path)
        hydrology_scenario = _hydrology_scenario_from_path(summary_path)
        metrics = _load_summary_metrics(summary_path)
        wtp_value = metrics["wtp_value"]
        if pd.isna(wtp_value):
            wtp_value = WTP_VALUES.get(wtp_label, None)
        reach_path = _matching_reach_path(summary_path)
        if not reach_path.exists():
            raise FileNotFoundError(
                f"Missing season reach file for scenario '{allocation_rule} {hydrology_scenario} {wtp_label}': {reach_path}"
            )
        weekly_path = _matching_weekly_path(summary_path)
        if not weekly_path.exists():
            raise FileNotFoundError(
                f"Missing season weekly file for scenario '{allocation_rule} {hydrology_scenario} {wtp_label}': {weekly_path}"
            )
        abundance_metrics = _load_abundance_metrics(reach_path)
        augmentation_metrics = _load_augmentation_metrics(weekly_path)
        baseline_path = data_dir / f"season_weekly_agmax_{hydrograph}_{wtp_label}_{wtp_value:.2f}.csv"
        agmax_withdrawals = _agmax_withdrawals_cfs_week(baseline_path) if baseline_path.exists() else float("nan")
        records.append(
            {
                "allocation_rule": allocation_rule,
                "hydrology_scenario": hydrology_scenario,
                "wtp": wtp_label,
                "wtp_value": wtp_value,
                "total_augmentation_cfs_week": augmentation_metrics["total_augmentation_cfs_week"],
                "total_augmentation_af": augmentation_metrics["total_augmentation_af"],
                "augmentation_pct_agmax_withdrawals": (
                    100 * augmentation_metrics["total_augmentation_cfs_week"] / agmax_withdrawals
                    if agmax_withdrawals > 0
                    else float("nan")
                ),
                "cost": metrics["cost"],
                "cost_per_af": (
                    metrics["cost"] / augmentation_metrics["total_augmentation_af"]
                    if augmentation_metrics["total_augmentation_af"] > 0
                    else float("nan")
                ),
                "gfr": metrics["gfr"],
                "gfr_per_af": (
                    metrics["gfr"] / augmentation_metrics["total_augmentation_af"]
                    if augmentation_metrics["total_augmentation_af"] > 0
                    else float("nan")
                ),
                "agmax_abundance": abundance_metrics["agmax_abundance"],
                "delta_abundance": abundance_metrics["delta_abundance"],
                "pct_delta_abundance": abundance_metrics["pct_delta_abundance"],
                "pct_attainable_abundance_gain": _pct_attainable_abundance_gain(
                    abundance_metrics["delta_abundance"], data_dir, hydrograph, wtp_label, wtp_value
                ),
                "roi": (
                    abundance_metrics["delta_abundance"] * 50000 / metrics["cost"]
                    if metrics["cost"] != 0
                    else float("nan")
                ),
            }
        )

    return pd.DataFrame(records).reset_index(drop=True)


def format_latex_multirow_table(df: pd.DataFrame) -> str:
    """Compare policies within each WTP level, with medoid and drought paired."""
    metrics = (
        ("total_augmentation_af", ",.0f"),
        ("augmentation_pct_agmax_withdrawals", ".1f"),
        ("cost_per_af", ",.0f"),
        ("gfr_per_af", ",.0f"),
        ("delta_abundance", ".1f"),
        ("pct_attainable_abundance_gain", ".1f"),
        ("roi", ".1f"),
    )
    lines = [
        r"{",
        r"\setlength{\tabcolsep}{0.8pt}",
        r"\noindent\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}rl>{\raggedright\arraybackslash}p{0.025\textwidth}*{7}{c}}",
        r"\midrule\midrule",
        r" & & & \multicolumn{2}{c}{\textsc{Augmentation}}"
        r" & \multicolumn{2}{c}{\textsc{Economic outcomes}} & \multicolumn{3}{c}{\textsc{Abundance}} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}",
        r"\shortstack{\textsc{WTP}\\(\$/$N^*$)} & \textsc{Policy} & & (AF) & Ag-max \%"
        r" & \shortstack{\textsc{Cost}\\(\$/AF)} & \shortstack{\textsc{GFR}/AF\\(\$)}"
        r" & $\Delta N^*$"
        r" & \shortstack{$\Delta N^*/\Delta N^*_{\max}$\\(\%)} & \shortstack{$\Delta N^*$/\\\$50K} \\",
        r"\midrule",
    ]

    def format_value(value, precision):
        if pd.isna(value):
            return "--"
        return format(value, precision)

    hydrographs = list(HYDROLOGY_MAP.values())
    is_agmax = df.allocation_rule.eq("Ag-max")
    baseline = df.loc[is_agmax].drop_duplicates("hydrology_scenario")
    blocks = [
        ("All", baseline),
        *((f"{wtp:,.0f}", block) for wtp, block in df.loc[~is_agmax].groupby("wtp_value", sort=True)),
    ]
    for wtp, block in blocks:
        for index, (policy, case) in enumerate(block.groupby("allocation_rule", sort=False)):
            if index:
                lines.append(r"\addlinespace[2pt]")
            pair = case.set_index("hydrology_scenario").loc[hydrographs]
            for hydro, row in pair.iterrows():
                cells = [format_value(row[metric], precision) for metric, precision in metrics]
                first = [wtp if index == 0 else "", policy] if hydro == hydrographs[0] else ["", ""]
                lines.append(" & ".join([*first, hydro, *cells]) + r" \\")
        lines.append(r"\midrule")
    lines.append(r"\end{tabular*}}")
    return "\n".join(lines)


if __name__ == "__main__":
    table = build_gfr_table()
    latex_table = format_latex_multirow_table(table)
    print(latex_table)
