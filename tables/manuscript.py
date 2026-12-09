"""Tables 1-5, A1, A4, A6, A7 and A10."""

from __future__ import annotations

import shutil

import pandas as pd

from model.ag_opportunity_cost import NODE_CROP_SHARES
from model.benefit_functions import HabitatValuationModel_1000ft
from analysis.s4_1_policies import CENTRAL_WTP_LABEL, WTP_CASES
from paths import INFO_FLEX_DIR, MANUAL_TABLES, INPUTS, TABLES
from tables.welfare import build_gfr_table, format_latex_multirow_table

OUT_DIR = TABLES
STATIC_DIR = MANUAL_TABLES


def _write(name: str, body: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / name).write_text(body.rstrip("\n") + "\n")
    print(f"% Saved: {OUT_DIR / name}")


def _thousands(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}".replace(",", "{,}")


# Table 3: crop shares by diversion

# Irrigated acreage served by each diversion (district records; not used by the model,
# whose duties in data/model_inputs/irr_demand.csv already include acreage).
DIVERSION_ACRES = {"DH": 2104, "DI1": 3467, "DP": 1918}
DIVERSION_LABELS = {"DH": "Highline", "DI1": "Icicle", "DP": "Peshastin"}
CROP_ROWS = (("PEAR", "Pears"), ("CHERRY", "Cherries"), ("APPLE", "Apples"), ("ALFALFA", "Alfalfa/grass hay"))


def crop_acreage_table() -> str:
    nodes = tuple(DIVERSION_LABELS)
    total = sum(DIVERSION_ACRES.values())
    rows = []
    for crop, label in CROP_ROWS:
        shares = [NODE_CROP_SHARES[n][crop] for n in nodes]
        combined = sum(NODE_CROP_SHARES[n][crop] * DIVERSION_ACRES[n] for n in nodes) / total
        rows.append(f"{label:<17} & " + " & ".join(f"{100 * s:.1f}\\%" for s in shares + [combined]) + r" \\")
    acres = " & ".join(_thousands(DIVERSION_ACRES[n]) for n in nodes) + f" & {_thousands(total)}"
    return "\n".join(
        [
            r"\centering",
            r"\setlength{\tabcolsep}{10pt}",
            "",
            r"\begin{tabularx}{\linewidth}{",
            r"    @{}",
            r"    >{\raggedright\arraybackslash}X",
            r"    rrrr",
            r"    @{}",
            r"}",
            r"\midrule",
            r"\midrule",
            r"\textsc{Crop} &",
            r"\textsc{Highline} &",
            r"\textsc{Icicle} &",
            r"\textsc{Peshastin} &",
            r"\textsc{Combined} \\",
            r"\midrule",
            *rows,
            r"\addlinespace",
            r"\midrule",
            rf"\textsc{{Total Acreage}} & {acres} \\",
            r"\midrule",
            r"\end{tabularx}",
        ]
    )


# Table 2: life-history parameters

# Rows: (label, timing text, model stage or None for the marine phase, capacity label)
LIFECYCLE_ROWS = (
    ("Spawning", "July--mid-September", "Spawning", r"$K_{\mathrm{spawn}}$"),
    ("Egg to fry", "August--May", "Egg_to_Fry", r"$\infty$"),
    ("Rearing", "May--October", "Rearing", r"$K_{\mathrm{rearing}}$"),
    ("Overwintering", "October--spring", "Overwinter", r"$\infty$"),
    ("Smolt to adult", "June onward", None, r"$\infty$"),
)
TRIBUTARY_REACH = "RI1-1"  # spawning occurs only in the tributaries; their calendars are identical


def lifecycle_table() -> str:
    vm = HabitatValuationModel_1000ft()
    rows = []
    for label, timing, stage, capacity in LIFECYCLE_ROWS:
        if stage is None:
            eta, duration, density = "---", "---", "---"
            productivity = f"${vm.marine_survival:.4f}$"
        else:
            key = (TRIBUTARY_REACH, stage)
            eta, duration = vm._stage_start_week[key], vm._stage_duration[key]
            productivity = f"${vm.stage_survival[stage]:g}$"
            if stage == "Spawning":
                density = f"${vm.density_by_stage[stage]:.1f}$"
            elif stage == "Rearing":
                density = f"${vm.density_by_stage[stage]:g}$"
            else:
                density = "---"
        rows.append(f"{label} & {timing} & {eta} & {duration} & {capacity} & {density} & {productivity} \\\\")
    return "\n".join(
        [
            r"\centering",
            r"\setlength{\tabcolsep}{2pt}",
            r"\begin{tabularx}{\linewidth}{",
            r"    >{\raggedright\arraybackslash\hsize=1.20\hsize}X",
            r"    >{\raggedright\arraybackslash\hsize=1.32\hsize}X",
            r"    >{\centering\arraybackslash\hsize=0.8\hsize}X",
            r"    >{\centering\arraybackslash\hsize=0.8\hsize}X",
            r"    >{\centering\arraybackslash\hsize=0.9\hsize}X",
            r"    >{\centering\arraybackslash\hsize=0.78\hsize}X",
            r"    >{\centering\arraybackslash\hsize=1.2\hsize}X",
            r"}",
            r"\midrule",
            r"\midrule",
            r"\textsc{Stage} & \textsc{Approximate timing} & \shortstack{\textsc{Start}\\\textsc{week} $\eta$} & "
            r"\shortstack{\textsc{Active}\\\textsc{weeks}} & \textsc{Capacity} & \shortstack{\textsc{Density}\\$\delta$} & "
            r"\shortstack{\textsc{Low-density}\\\textsc{survival}\\$p_\ell$} \\",
            r"\midrule",
            *rows,
            r"\midrule",
            r"\end{tabularx}",
        ]
    )


# Table 4: yields and prices

YIELD_TABLE_ROWS = (  # (crop, label, yield source and period, price geography)
    ("APPLE", "Apple", "Washington NASS, 2019--2024", "U.S."),
    ("ALFALFA", "Alfalfa/grass hay", "Wenatchee CropSyst, 1980--2019", "Washington"),
    ("CHERRY", "Sweet cherry", "Washington NASS, 2007--2024", "U.S."),
    ("PEAR", "Pear", "Washington NASS, 2007--2024", "U.S."),
)


def yield_price_table() -> str:
    revenue = pd.read_csv(INPUTS / "crop_revenue.csv").set_index("crop")
    data = {crop: (row.yield_lb_per_acre, row.price_usd_per_lb) for crop, row in revenue.iterrows()}
    rows = [
        f"{label:<16} & {_thousands(data[crop][0])} & {source} & {data[crop][1]:.2f} \\\\"
        for crop, label, source, _ in YIELD_TABLE_ROWS
    ]
    return "\n".join(
        [
            r"\centering",
            r"\setlength{\tabcolsep}{3pt}",
            r"\renewcommand{\arraystretch}{1.05}",
            "",
            r"\begin{tabularx}{\linewidth}{",
            r"  >{\raggedright\arraybackslash}p{3.3cm}",
            r"  *{3}{>{\centering\arraybackslash}X}",
            r"}",
            r"\midrule",
            r"\midrule",
            r"\textsc{Crop} & \textsc{Mean Yield (lb/acre)} & \textsc{Yield Source and Period} & "
            r"\textsc{Mean Farm-Gate Price, 2019--2024 (2024 USD/lb)} \\",
            r"\midrule",
            *rows,
            r"\midrule",
            r"\end{tabularx}",
        ]
    )


# Table A1: weekly vs fixed-share curtailment

A1_DATA_DIR = INFO_FLEX_DIR
A1_PANELS = (
    ("flow_only", "Uniform streamflow value"),
    ("basin", "Uniform habitat value"),
    ("reach", "Habitat value by reach"),
    ("reach_week", "Habitat value by reach and week"),
    ("stage_reach_week", "Habitat value by reach, week, and life stage"),
    ("nonlinear", "Full life cycle model"),
)
A1_COLUMNS = ("aug_af", "cost", "delta_n", "gfr")
A1_WTP = WTP_CASES[CENTRAL_WTP_LABEL]
A1_HEADER = r"""{
\setlength{\tabcolsep}{3pt}
\noindent\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}p{0.28\textwidth}*{4}{>{\centering\arraybackslash}X}@{\hspace{10pt}}>{\centering\arraybackslash}X}
\midrule\midrule
 & \multicolumn{4}{c}{\textsc{vs. weekly, same information}} & \shortstack{vs. weekly\\\textsc{W-max}} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-6}
\textsc{Information scenario} & \shortstack{\textsc{Augm.}\\ratio} & \shortstack{\textsc{Cost}\\ratio} & \shortstack{$\Delta N^*$\\ratio} & \shortstack{\textsc{GFR}\\ratio} & \shortstack{\textsc{GFR}\\ratio} \\
\midrule
"""


def build_fullseason_table() -> pd.DataFrame:
    comparisons = pd.read_csv(A1_DATA_DIR / "paired_comparison.csv")
    comparisons = comparisons.loc[comparisons.WTP.eq(A1_WTP)].set_index(["allocation", "hydro"])
    ratios = {
        target: comparisons[f"{source}_fixed"] / comparisons[f"{source}_weekly"]
        for target, source in zip(A1_COLUMNS, ("AF", "cost", "dN", "welfare"))
    }
    approximation = pd.DataFrame(ratios).assign(wmax_gfr=comparisons.pct_wmax_fixed / 100)
    runs = pd.read_csv(A1_DATA_DIR / "fullseason" / "fullseason_runs.csv")
    wide = runs.loc[runs.WTP.eq(A1_WTP)].pivot(index="hydrograph", columns="mode", values=list(A1_COLUMNS))
    nonlinear = pd.DataFrame({c: wide[(c, "fixed_share")] / wide[(c, "weekly")] for c in A1_COLUMNS})
    nonlinear.loc[wide[("gfr", "fixed_share")] <= 0, ["aug_af", "cost"]] = float("nan")
    nonlinear["wmax_gfr"] = nonlinear.gfr
    nonlinear.index = pd.MultiIndex.from_product([["nonlinear"], nonlinear.index], names=approximation.index.names)
    return pd.concat([approximation, nonlinear])


def format_fullseason_table(table: pd.DataFrame) -> str:
    def format_ratio(value):
        if pd.isna(value):
            return "--"
        return f"${value:.2f}$" if value < 0 else f"{value:.2f}"

    lines = [A1_HEADER.replace("<WTP>", f"{A1_WTP:,.0f}".replace(",", "{,}")).rstrip()]
    for letter, (allocation, title) in zip("ABCDEFG", A1_PANELS):
        medoid = table.loc[(allocation, "medoid"), [*A1_COLUMNS, "wmax_gfr"]]
        drought = table.loc[(allocation, "drought"), [*A1_COLUMNS, "wmax_gfr"]]
        pairs = [f"{format_ratio(m)}/{format_ratio(d)}" for m, d in zip(medoid, drought)]
        lines.append(" & ".join([rf"\textsc{{{letter}. {title}}}", *pairs]) + r" \\")
        lines.append(r"\midrule")
    lines.append(r"\end{tabularx}}")
    return "\n".join(lines)



# Table A6: periodicity

PERIODICITY_FILES = (("W", "main"), ("I", "icicle"), ("P", "peshastin"))
PERIODICITY_STAGES = (
    ("S", "Chinook_Spawning"),
    ("E--F", "Chinook_Egg_to_Fry"),
    ("R", "Chinook_Rearing"),
    ("O", "Chinook_Overwinter"),
)
CELL = {1.0: r"\one", 0.5: r"\half", 0.0: r"\zero"}
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def periodicity_table() -> str:
    body = []
    for code, name in PERIODICITY_FILES:
        df = pd.read_csv(INPUTS / f"periodicity_{name}.csv", encoding="utf-8-sig")
        if len(df) != 24:
            raise ValueError(f"periodicity_{name}.csv must have 24 half-month rows")
        body.append(rf"\multirow{{4}}{{*}}{{{code}}}")
        for i, (label, column) in enumerate(PERIODICITY_STAGES):
            cells = [CELL[float(v)] for v in df[column]]
            chunks = [" & ".join(cells[k : k + 6]) for k in range(0, 24, 6)]
            end = r" \\"
            body.append(f"  & {label} &")
            body.extend(f"    {chunk}" + (" &" if k < 3 else end) for k, chunk in enumerate(chunks))
        body.append(r"\midrule")
        body.append("")
    months = " &\n".join(rf"\multicolumn{{2}}{{c}}{{\textsc{{{m}}}}}" for m in MONTHS)
    halves = " & ".join(["H1 & H2"] * 12)
    return "\n".join(
        [
            r"{",
            r"\definecolor{mygray}{gray}{0.6}",
            r"\definecolor{mylightgray}{gray}{0.85}",
            "",
            r"\newcommand{\one}{\cellcolor{mygray}1}",
            r"\newcommand{\half}{\cellcolor{mylightgray}0.5}",
            r"\newcommand{\zero}{\cellcolor{white}0}",
            "",
            r"\setlength{\tabcolsep}{2.5pt}",
            r"\renewcommand{\arraystretch}{1.05}",
            "",
            r"\begin{tabularx}{\linewidth}{",
            r"    >{\raggedright\arraybackslash}X",
            r"    >{\raggedright\arraybackslash}X",
            r"    *{24}{c}",
            r"}",
            r"\midrule\midrule",
            r"\textsc{R} & \textsc{$\ell$} &",
            months + r" \\",
            f"& & {halves} \\\\",
            r"\midrule",
            "",
            *body[:-2],
            r"\midrule",
            r"\end{tabularx}",
            "}",
        ]
    )


# Static tables

MIFR_COLUMNS = {
    "DI": 0,
    "DP": 1,
    "DH": 2,
}  # data/model_inputs/mifr.csv column -> Table A4 gauge column (0-based after Month, Day)


def check_mifr_table() -> None:
    """The model's MIFR floors (data/model_inputs/mifr.csv) must match the rows of Table A4."""
    text = (STATIC_DIR / "table_a4_mifrs.tex").read_text()
    rows, month = {}, None
    for line in text.splitlines():
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        if len(cells) == 5 and cells[1].isdigit():
            month = cells[0] or month
            rows[f"{int(cells[1])}-{month}"] = cells[2:]
    mifr = pd.read_csv(INPUTS / "mifr.csv", encoding="utf-8-sig")
    for _, r in mifr.iterrows():
        table_row = rows[r["DATE"]]
        for column, k in MIFR_COLUMNS.items():
            if float(table_row[k]) != float(r[column]):
                raise ValueError(
                    f"Table A4 {r['DATE']} column {k} = {table_row[k]}, but mifr.csv {column} = {r[column]}"
                )


def copy_static_tables() -> None:
    check_mifr_table()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(STATIC_DIR.glob("*.tex")):
        shutil.copyfile(path, OUT_DIR / path.name)
        print(f"% Copied: {OUT_DIR / path.name}")


# Table A10: sensitivity to the pear response ratio
PEAR_ROWS = (
    ("wmax_af", "W-max augmentation (AF)", 0),
    ("wmax_delta_n", r"W-max $\Delta N^*$", 2),
    ("wmax_gfr", r"W-max \textsc{GFR} (\$)", 0),
    ("fixed_share_pct", r"Fixed-share \textsc{GFR} (\% of weekly)", 1),
    ("nmax_gfr", r"N-max \textsc{GFR} (\$ million)", 2),
    ("mifr_gfr", r"MIFR \textsc{GFR} (\$ million)", 2),
)
PEAR_SCALE = {"nmax_gfr": 1e-6, "mifr_gfr": 1e-6}


def pear_ratio_table() -> str:
    from data_prep.s3_4_crop_costs import load_fruit_inputs
    from analysis.a6_pear_ratio import OUT_DIR as PEAR_DIR, PEAR_RATIO

    base_r = load_fruit_inputs()["lopez_ratio"]
    df = pd.read_csv(PEAR_DIR / "comparison.csv").set_index(["WTP", "hydrograph", "case"])
    lines = [
        "{",
        r"\setlength{\tabcolsep}{3pt}",
        r"\noindent\begin{tabularx}{\textwidth}{rl*{4}{>{\centering\arraybackslash}X}}",
        r"\midrule\midrule",
        r" & & \multicolumn{2}{c}{\textsc{Medoid} ($y^*$)} & \multicolumn{2}{c}{\textsc{Drought} ($\underline{y}$)} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        rf"\shortstack{{\textsc{{WTP}}\\(\$/$N^*$)}} & \textsc{{Outcome}} & $r={base_r:.2f}$ & $r={PEAR_RATIO:g}$ & $r={base_r:.2f}$ & $r={PEAR_RATIO:g}$ \\",
        r"\midrule",
    ]
    for i, wtp in enumerate(sorted(df.index.get_level_values("WTP").unique())):
        if i:
            lines.append(r"\midrule")
        for j, (column, label, digits) in enumerate(PEAR_ROWS):
            cells = [
                _thousands(df.loc[(wtp, h, case), column] * PEAR_SCALE.get(column, 1), digits)
                for h in ("medoid", "drought")
                for case in ("baseline", "pear_ratio")
            ]
            lines.append(f"{_thousands(wtp) if j == 0 else ''} & {label} & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule", r"\end{tabularx}}"]
    return "\n".join(lines)


def main() -> None:
    _write("table_2_full_lifecycle.tex", lifecycle_table())
    _write("table_3_crop_acreage_wenatchee_summary.tex", crop_acreage_table())
    _write("table_4_yield_prices.tex", yield_price_table())
    _write("table_5_annual_results.tex", format_latex_multirow_table(build_gfr_table()))
    _write("table_a1_fullseason.tex", format_fullseason_table(build_fullseason_table()))
    _write("table_a6_periodicity.tex", periodicity_table())
    _write("table_a10_pear_ratio.tex", pear_ratio_table())
    copy_static_tables()


if __name__ == "__main__":
    main()
